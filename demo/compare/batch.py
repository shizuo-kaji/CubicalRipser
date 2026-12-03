#!/usr/bin/env python3
"""Compare external cubical PH programs to the V/T CubicalRipser CLIs."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from functools import partial
import hashlib
from importlib import metadata
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from typing import Callable

import numpy as np

from .cubicle import prepare_cocube, prepare_cubicle
from .dipha import prepare_dipha
from .gudhi_adapter import prepare_gudhi
from .morse import prepare_diamorse, prepare_homccube
from .perseus import prepare_perseus
from .samples import prepare_sample


ROOT = Path(__file__).resolve().parents[2]
# Display name, reference construction, supported input dimensions, adapter.
TOOLS = {
    "cucube": ("cuCube", "T", (2,), prepare_cocube),
    "cubicle": ("Cubicle", "T", (2, 3), prepare_cubicle),
    "diamorse": ("diamorse", "V", (3,), prepare_diamorse),
    "dipha": ("DIPHA", "V", (2, 3), prepare_dipha),
    "gudhi-v": ("GUDHI", "V", (2, 3), partial(prepare_gudhi, construction="V")),
    "gudhi-t": ("GUDHI", "T", (2, 3), partial(prepare_gudhi, construction="T")),
    "homccube": ("HomCCube", "V", (2, 3), prepare_homccube),
    "perseus": ("Perseus", "T", (2, 3), prepare_perseus),
}


def byte_image(values: np.ndarray) -> np.ndarray:
    if not isinstance(values, np.ndarray) or values.ndim not in (2, 3) or values.size == 0:
        raise ValueError("provide a nonempty 2D image or 3D volume")
    if values.dtype.kind not in "buif" or not (values.min() >= 0 and values.max() <= 255):
        raise ValueError("intensities must be integers in [0, 255]")
    image = np.asarray(values, dtype=np.uint8, order="C")
    if values.dtype.kind == "f" and not np.array_equal(image, values):
        raise ValueError("fractional intensities cannot be represented as uint8")
    return image


def datasets(paths, seed):
    if paths:
        for path in paths:
            yield str(path), path
    else:
        rng = np.random.Generator(np.random.PCG64(seed))
        for shape in [(96, 128), (24, 28, 32)]:
            yield f"Seeded {len(shape)}D noise", rng.integers(0, 256, size=shape, dtype=np.uint8)


def prepare_reference(cli_dir, construction, work, values):
    name = "cubicalripser" if construction == "V" else "tcubicalripser"
    if os.name == "nt":
        name += ".exe"
    binary = cli_dir / name
    if not binary.is_file():
        binary = cli_dir / "Release" / name
    if not binary.is_file():
        raise FileNotFoundError(f"Build {name} in {cli_dir} or pass --cli-dir")
    src, out = work / "image.npy", work / "pairs.npy"
    np.save(src, values.astype(np.float64))
    command = [str(binary), "--maxdim", str(values.ndim - 1), "--output", str(out), str(src)]
    def read_pairs():
        table = np.load(out, allow_pickle=False)
        if table.ndim != 2 or table.shape[1] < 3:
            raise ValueError("expected a CubicalRipser persistence table")
        return table[:, :3]

    return command, read_pairs


def canonical_barcode(pairs, ndim):
    bars = np.asarray(pairs)
    if bars.ndim != 2 or bars.shape[1] != 3:
        raise ValueError("expected (dimension, birth, death) rows")
    dim, birth, death = bars.T
    essential = np.isposinf(death) | (death == np.finfo(np.float64).max)
    if not np.all((dim >= 0) & (dim < ndim) & (dim == np.floor(dim))):
        raise ValueError("invalid homology dimension")
    valid_birth = (birth >= 0) & (birth <= 255) & (birth == np.floor(birth))
    valid_death = essential | ((death <= 255) & (death == np.floor(death)))
    if not np.all(valid_birth & valid_death & (death >= birth)):
        raise ValueError("invalid birth or death on the uint8 filtration")
    kept = bars[essential | (death > birth)].astype(np.float64, copy=False)
    kept[kept[:, 2] == np.finfo(np.float64).max, 2] = np.inf
    return kept[np.lexsort((kept[:, 2], kept[:, 1], kept[:, 0]))]


def difference(expected, actual):
    def counts(bars):
        return Counter(map(tuple, bars.tolist()))

    wanted, found = counts(expected), counts(actual)
    parts = []
    for label, delta in [("missing", wanted - found), ("extra", found - wanted)]:
        if delta:
            bar, multiplicity = next(iter(delta.items()))
            parts.append(f"{sum(delta.values())} {label} (e.g. {tuple(map(float, bar))} × {multiplicity})")
    return ", ".join(parts)


def tail(path):
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 1200))
        return stream.read().decode(errors="replace").strip()


def run_process(command, work):
    stdout_path, stderr_path = work / "stdout.txt", work / "stderr.txt"
    # diamorse has two successive executables. Reap each child directly so
    # the first stage's peak is included on macOS as well as Linux.
    commands = command if isinstance(command[0], list) else [command]
    peaks = []
    with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
        start = time.perf_counter()
        for args in commands:
            with subprocess.Popen(args, cwd=work, stdout=stdout, stderr=stderr) as process:
                if sys.platform in ("darwin", "linux"):
                    _, status, usage = os.wait4(process.pid, 0)
                    process.returncode = os.waitstatus_to_exitcode(status)
                    peaks.append(usage.ru_maxrss / (1024 ** 2 if sys.platform == "darwin" else 1024))
                else:
                    process.wait()
            if process.returncode:
                detail = tail(stderr_path) or tail(stdout_path)
                raise RuntimeError(f"{Path(args[0]).name} exited {process.returncode}: {detail}")
        elapsed_ms = (time.perf_counter() - start) * 1000
    return elapsed_ms, max(peaks, default=None)


@dataclass
class Measurement:
    barcode: np.ndarray
    ms: float
    mib: float | None


class Unavailable(Exception):
    """The requested software or one of its runtime dependencies is absent."""


def measure(prepare: Callable, image, runs, warmup, *, cubicle=False):
    timings, peaks = [], []
    first = None
    cubicle_configs = None
    for attempt in range(warmup + runs):
        with TemporaryDirectory(prefix="cubical-ph-") as tmp:
            work = Path(tmp).resolve()
            if cubicle_configs is not None:
                (work / "configs_3.txt").write_bytes(cubicle_configs)
            try:
                command, read_pairs = prepare(work, image)
                elapsed, peak = run_process(command, work)
            except (FileNotFoundError, ModuleNotFoundError) as exc:
                raise Unavailable(str(exc)) from exc
            # Missing output from a successful process is a tool error.
            current = canonical_barcode(read_pairs(), image.ndim)
            if cubicle and warmup > 0 and attempt == 0:
                # Cubicle generates this reusable signature list on first use.
                # Keep it for this dataset; all diagrams stay in their trial.
                cubicle_configs = (work / "configs_3.txt").read_bytes()
        if first is None:
            first = current
        elif not np.array_equal(current, first):
            raise ValueError("the barcode changed between trials")
        if attempt >= warmup:
            timings.append(elapsed)
            if peak is not None:
                peaks.append(peak)
    return Measurement(first, statistics.median(timings), statistics.median(peaks) if peaks else None)


def source_revision(directory):
    if not (directory / ".git").exists():
        return "unknown"
    try:
        revision = subprocess.check_output(
            ["git", "-C", str(directory), "rev-parse", "--short=12", "HEAD"], text=True
        ).strip()
        diff = subprocess.run(["git", "-C", str(directory), "diff", "--quiet", "HEAD", "--"])
        return revision + (" (local edits)" if diff.returncode == 1 else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def cell(text):
    return " ".join(str(text).split()).replace("|", r"\|")


def row(name, construction, status, result=None, reference=None, note="", finite_only=False):
    if result is None:
        values = ["—"] * 5
    else:
        essential = np.count_nonzero(np.isinf(result.barcode[:, 2]))
        values = [
            str(len(result.barcode) - essential),
            "—" if finite_only else str(essential),
            f"{result.ms:.2f}",
            f"{result.ms / reference.ms:.2f}×" if reference else "—",
            f"{result.mib:.1f}" if result.mib is not None else "—",
        ]
    return "| " + " | ".join(map(cell, [name, construction, status, *values, note or "—"])) + " |"


def compare_dataset(args, name, image):
    lines = [
        f"## {cell(name)}", "",
        f"Shape {' × '.join(map(str, image.shape))}. uint8 SHA-256 `{hashlib.sha256(image).hexdigest()}`.", "",
        "| Program | Construction | Result | Finite bars | Essential bars | Median ms | Time / reference | Peak RSS MiB | Detail |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    unsupported = {}
    for key in args.tools:
        dimensions = TOOLS[key][2]
        if image.ndim not in dimensions:
            supported = " and ".join(f"{d}D" for d in dimensions)
            unsupported[key] = f"Adapter supports {supported}"
        elif key == "cucube" and min(image.shape) < 2:
            unsupported[key] = "cuCube needs at least 2 × 2 pixels"
    needed = {TOOLS[key][1] for key in args.tools if key not in unsupported}
    refs = {}
    failed = False
    compared = 0
    for construction in ("V", "T"):
        if construction not in needed:
            continue
        prepare = partial(prepare_reference, args.cli_dir, construction)
        try:
            refs[construction] = measure(prepare, image, args.runs, args.warmup)
            lines.append(row("CubicalRipser", construction, "REFERENCE", refs[construction]))
        except (Unavailable, OSError, ValueError, RuntimeError, EOFError) as exc:
            failed = True
            lines.append(row("CubicalRipser", construction, "ERROR", note=exc))

    for key in args.tools:
        label, construction, _, prepare = TOOLS[key]
        reference = refs.get(construction)
        if key in unsupported:
            lines.append(row(label, construction, "N/A", note=unsupported[key]))
            continue
        if reference is None:
            lines.append(row(label, construction, "SKIP", note="Reference failed"))
            continue
        try:
            result = measure(partial(prepare, args.software_dir), image, args.runs, args.warmup,
                             cubicle=(key == "cubicle"))
            expected, actual = reference.barcode, result.barcode
            finite_only = key in ("cubicle", "cucube")
            if finite_only:
                expected = expected[np.isfinite(expected[:, 2])]
                actual = actual[np.isfinite(actual[:, 2])]
            matched = np.array_equal(expected, actual)
            detail = "" if matched else difference(expected, actual)
            lines.append(row(label, construction, "MATCH" if matched else "MISMATCH", result, reference, detail, finite_only))
            compared += 1
            failed |= not matched
        except Unavailable as exc:
            lines.append(row(label, construction, "SKIP", note=exc))
            failed |= args.require_all
        except (ValueError, RuntimeError, OSError, ImportError, EOFError) as exc:
            lines.append(row(label, construction, "ERROR", note=exc))
            failed = True
    return lines, failed, compared


def main(argv=None):
    default_software = ROOT / "internal_notes" / "other_software"
    if not default_software.exists() and (ROOT / "other_software").is_dir():
        default_software = ROOT / "other_software"
    parser = argparse.ArgumentParser(prog="python -m demo.compare software", description=__doc__)
    parser.add_argument("--software-dir", type=Path, default=default_software, help="directory containing the external program checkouts")
    parser.add_argument("--cli-dir", type=Path, default=ROOT / "build", help="CubicalRipser Release binary directory")
    parser.add_argument("--tools", nargs="+", choices=[*TOOLS, "gudhi"], default=list(TOOLS),
                        type=lambda name: "cucube" if name.lower() == "cocube" else name.lower(),
                        help="external tools to compare (gudhi runs both V and T)")
    parser.add_argument("--input", type=Path, action="append",
                        help="2D/3D .npy with integral intensities 0–255 (repeatable). "
                             "Missing sample/bonsai128.npy and sample/bonsai256.npy are fetched automatically.")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42, help="seed for the default image and volume")
    parser.add_argument("--require-all", action="store_true", help="fail if an applicable tool is unavailable")
    parser.add_argument("--report", type=Path, default=ROOT / "demo/logs/software-comparison.md")
    args = parser.parse_args(argv)
    selected = []
    for name in args.tools:
        selected.extend(("gudhi-v", "gudhi-t") if name == "gudhi" else (name,))
    args.tools = list(dict.fromkeys(selected))
    if args.runs < 1 or args.warmup < 0 or args.seed < 0:
        parser.error("runs must be positive and warmup/seed must be nonnegative")
    args.software_dir = args.software_dir.resolve()
    args.cli_dir = args.cli_dir.resolve()
    run_conditions = f"Median of {args.runs} fresh processes after {args.warmup} warm-up(s)."
    if not args.input:
        run_conditions += f" NumPy PCG64 seed {args.seed}."
    if "cubicle" in args.tools:
        if args.warmup:
            run_conditions += " Cubicle reuses the signature list generated by the first warm-up for each input."
        else:
            run_conditions += " Cubicle generates its signature list in every measured trial."
    lines = [
        "# Cubical persistence comparison", "",
        f"{datetime.now().astimezone().isoformat(timespec='seconds')} · {platform.system()} {platform.release()} "
        f"{platform.machine()} · Python {platform.python_version()} · NumPy {np.__version__}", "",
        run_conditions, "",
        "Each program reads a native input file and writes its diagram. Wall time includes startup, input and output. "
        "Input conversion and barcode comparison take place outside the timed process. "
        "Peak RSS is the median OS-reported process high-water mark on macOS/Linux, in MiB. For diamorse it is the larger "
        "of the two stage peaks in each trial. GPU memory is excluded.", "",
        "MATCH requires exact equality of positive-length (dimension, birth, death) intervals, including multiplicities, "
        "with the indicated CubicalRipser sublevel construction. The comparison includes essential intervals "
        "for every tool that reports them. Cubicle and cuCube report finite intervals only. "
        "Time ratios use the matching CubicalRipser CLI for this input.", "",
        f"CLI directory: `{args.cli_dir}`  ", f"Software directory: `{args.software_dir}`", "",
        "| Program | Source revision or package version |", "| --- | --- |",
        f"| CubicalRipser | {source_revision(ROOT)} |",
    ]
    versions = {}
    for key in args.tools:
        name = TOOLS[key][0]
        if name in versions:
            continue
        if name == "GUDHI":
            try:
                versions[name] = metadata.version("gudhi")
            except metadata.PackageNotFoundError:
                versions[name] = "not installed"
        else:
            directory = "cocube" if key == "cucube" else key
            versions[name] = source_revision(args.software_dir / directory)
    lines.extend(f"| {name} | {version} |" for name, version in versions.items())
    failed = False
    compared = 0
    for name, source in datasets(args.input, args.seed):
        try:
            if isinstance(source, Path):
                path = prepare_sample(source, ROOT / "sample")
                image = byte_image(np.load(path, allow_pickle=False))
            else:
                image = source
        except (OSError, ValueError, EOFError) as exc:
            lines.extend(["", f"## {cell(name)}", "", f"Input ERROR — {cell(exc)}"])
            failed = True
            continue
        section, problem, count = compare_dataset(args, name, image)
        lines.extend(["", *section])
        failed |= problem
        compared += count
    if not compared:
        lines.extend(["", "No external barcode was compared."])
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(args.report.resolve())
    return int(failed or compared == 0)
