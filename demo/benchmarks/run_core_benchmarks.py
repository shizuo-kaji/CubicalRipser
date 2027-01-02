# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""Check and time all nonperiodic degrees over F2. See README.md for the protocol."""
from __future__ import annotations

import argparse
from collections import Counter
import datetime
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import time

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]

# SHA-256 of the C-order little-endian float64 values returned by
# datasets.fetch("bonsai"), sampled at step 2 or 1 on all three axes.
BONSAI_SHA256 = {
    128: "bf2cbd003445bc92ea37985970560bccc135a886fb50740f4e6a6314decdc05d",
    256: "f58e8a164c9b15c3736f2934c26a7a83497c4391a5ce8121fcd2130412347023",
}


def peak_rss_mib() -> float:
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        GetCurrentProcess = ctypes.windll.kernel32.GetCurrentProcess
        GetCurrentProcess.restype = wintypes.HANDLE
        handle = GetCurrentProcess()
        fn = ctypes.windll.kernel32.K32GetProcessMemoryInfo
        fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
        fn.restype = wintypes.BOOL
        if not fn(handle, ctypes.byref(pmc), pmc.cb):
            raise OSError("K32GetProcessMemoryInfo failed")
        return pmc.PeakWorkingSetSize / (1024.0 * 1024.0)
    import resource
    unit = 2**20 if sys.platform == "darwin" else 2**10
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / unit


def _check_bonsai(values, size):
    if values.shape != (size,) * 3 or values.dtype.kind not in "fiu":
        raise ValueError(f"Expected a numeric Bonsai volume of shape {(size,) * 3}")
    digest = hashlib.sha256(np.ascontiguousarray(values, dtype="<f8")).hexdigest()
    if digest != BONSAI_SHA256[size]:
        raise ValueError(f"Unexpected values in bonsai{size}.npy; check the source and sampling")


def ensure_bonsai_samples(sample_dir: Path) -> tuple[Path, Path]:
    sample_dir.mkdir(parents=True, exist_ok=True)
    samples = {size: sample_dir / f"bonsai{size}.npy" for size in (128, 256)}
    missing = []
    for size, path in samples.items():
        if path.exists():
            _check_bonsai(np.load(path, mmap_mode="r"), size)
        else:
            missing.append(size)
    if missing:
        from cripser import datasets
        vol = np.asarray(datasets.fetch("bonsai"))
        for size in missing:
            step = 256 // size
            values = np.ascontiguousarray(vol[::step, ::step, ::step])
            _check_bonsai(values, size)
            np.save(samples[size], values)
    return samples[128], samples[256]


def make_array_local(spec: dict) -> np.ndarray:
    if spec["kind"] == "file":
        return np.ascontiguousarray(np.load(spec["path"]), dtype=np.float64)
    if spec["kind"] == "uniform":
        return np.random.default_rng(spec["seed"]).random(tuple(spec["shape"]), dtype=np.float64)
    if spec["kind"] == "grf":
        from cripser import datasets
        return np.ascontiguousarray(
            datasets.gaussian_random_field(tuple(spec["shape"]), sigma=spec["sigma"], seed=spec["seed"]),
            dtype=np.float64,
        )
    raise ValueError(spec)


def _method(x, name, construction, **options):
    """Import before timing. Return the public API's native output."""
    d = x.ndim
    cells = {"V": "vertices", "T": "top_dimensional_cells"}[construction]
    if name == "gudhi_cc":
        import gudhi

        def compute():
            cc = gudhi.CubicalComplex(**{cells: x})
            cc.compute_persistence(homology_coeff_field=2, min_persistence=0)
            return [cc.persistence_intervals_in_dimension(k) for k in range(d)]
        return compute
    if name == "gudhi_sk":
        from gudhi.sklearn.cubical_persistence import CubicalPersistence

        def transform():
            tr = CubicalPersistence(list(range(d)), input_type=cells, homology_coeff_field=2,
                                    min_persistence=0)
            return tr.fit_transform([x])[0]
        return transform
    if name == "flash":
        import flash_cubical
        return lambda: flash_cubical.compute(x).values

    import cripser
    if name == "full":
        options.update(critical=False, n_threads=1)
    elif name != "options":
        options.update(critical=True, n_threads=int(name))
    options.setdefault("maxdim", d - 1)
    return lambda: cripser.compute_ph(x, filtration=construction, **options)


def _diagram(result, name, d):
    if name.startswith("gudhi"):
        if len(result) != d:
            raise ValueError("Expected an interval array for each degree")
        table = np.concatenate([np.column_stack((np.full(len(p), k), np.reshape(p, (-1, 2))))
                                for k, p in enumerate(result)])
    elif name == "flash":
        table = result[:, [2, 0, 1]]
    else:
        table = result[:, :3]
    return table[np.lexsort(table.T[::-1])]


def _summary(times):
    q1, q3 = np.percentile(times, [25, 75])
    return dict(median_ms=median(times), raw_ms=times, iqr_ms=float(q3 - q1))


def _measure(methods, repeats):
    samples = {name: [] for name in methods}
    names = list(methods)
    for i in range(repeats):
        start = i % len(names)
        for name in names[start:] + names[:start]:
            fn = methods[name]
            t = time.perf_counter()
            result = fn()
            samples[name].append((time.perf_counter() - t) * 1000)
            del result
    return {key: _summary(v) for key, v in samples.items()}


def _peak(spec, name, construction, **options):
    """Use a fresh interpreter. Exclude subsequent sorting and verification."""
    config = json.dumps([spec, name, construction, options])
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO_ROOT), env.get("PYTHONPATH")]))
    output = subprocess.check_output([sys.executable, "-X", "utf8", __file__, "--worker", config],
                                     env=env, encoding="utf-8")
    return json.loads(output.strip().splitlines()[-1])


def _worker(spec, name, construction, options):
    x = make_array_local(spec)
    result = _method(x, name, construction, **options)()
    peak = peak_rss_mib()
    # Compare every interval, including multiplicity and infinite deaths.
    info = dict(peak_rss_mib=peak, rows=len(result))
    if name != "options":
        observed = _diagram(result, name, x.ndim)
        if name != "0":
            expected = _method(x, "0", construction)()
            np.testing.assert_array_equal(observed, _diagram(expected, "0", x.ndim))
            if name in ("1", "full") and result.tobytes() != expected.tobytes():
                raise AssertionError("The full output including locations changed")
        info.update(rows=len(observed), sha256=hashlib.sha256(observed).hexdigest(),
                    counts=np.bincount(observed[:, 0].astype(int), minlength=x.ndim).tolist(),
                    essential=int(np.isposinf(observed[:, 2]).sum()))
    print(json.dumps(info))


def compare(name, spec, construction, repeats, *, flash=False, large=False, quick=False):
    x = make_array_local(spec)
    d = x.ndim
    names = ["0", "1", "gudhi_cc", "gudhi_sk"]
    if flash and construction == "V" and d == 3:
        names.append("flash")
    if 3 <= d and not large:
        names.append("full")
    row = dict(dataset=name, shape=list(x.shape), construction=construction,
               input_sha256=hashlib.sha256(x.astype("<f8", copy=False)).hexdigest(), methods={})
    records = row["methods"]
    timed = {}
    # The large case checks correctness and peak memory only, for all methods.
    if not large:
        for key in names:
            fn = timed[key] = _method(x, key, construction)
            raw = fn()
            a = _diagram(raw, key, d)
            if key == "0":
                ref, ref_bytes = a, raw.tobytes()
            else:
                np.testing.assert_array_equal(a, ref)
                if key in ("1", "full") and raw.tobytes() != ref_bytes:
                    raise AssertionError(f"Output changed for {name} {construction} {key}")
            del raw, a
        row.update(rows=len(ref), counts=np.bincount(ref[:, 0].astype(int), minlength=d).tolist())
        del ref, ref_bytes
        records.update(_measure(timed, repeats))
    for key in names:
        rec = records.setdefault(key, {})
        if not quick:
            rec.update(_peak(spec, key, construction))
            if key == "0":
                row.update(rows=rec["rows"], counts=rec["counts"])
        print(name, construction, key, rec.get("median_ms"), rec.get("peak_rss_mib"), flush=True)
    row["checked_against"] = names[1:]
    return row


def provenance():
    import cripser
    info = dict(timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                python=sys.version.split()[0], numpy=np.__version__, cripser=cripser.__version__,
                source_digest=cripser._cripser._source_digest,
                script_sha256=hashlib.sha256(Path(__file__).read_text(encoding="utf-8").encode()).hexdigest())
    for package in ("gudhi", "scikit-learn", "flash-cubical"):
        try:
            info[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    if (REPO_ROOT / ".git").exists():
        try:
            def git(*args):
                return subprocess.check_output(["git", *args], cwd=REPO_ROOT, stderr=subprocess.DEVNULL,
                                               encoding="utf-8").strip()
            info["git_commit"] = git("rev-parse", "HEAD")
            info["git_dirty"] = bool(git("status", "--porcelain", "--untracked-files=no"))
        except (OSError, subprocess.CalledProcessError):
            pass
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("benchmark_results/core_benchmarks.json"))
    parser.add_argument("--sample-dir", type=Path, default=REPO_ROOT / "sample")
    parser.add_argument("--quick", action="store_true", help="Check small generated arrays offline")
    parser.add_argument("--flash", action="store_true", help="Include Flash Cubical for 3D V")
    parser.add_argument("--large", action="store_true", help="Only check Bonsai 256 and measure peak RSS")
    parser.add_argument("--extras", action="store_true", help="Also exercise optional features")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        _worker(*json.loads(args.worker))
        return
    if sum([args.quick, args.large, args.extras]) > 1:
        parser.error("Use --quick, --large or --extras separately")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    runs = 2 if args.quick else 5
    results = dict(system=provenance(), settings=dict(warmup=1, runs=runs, seed=107, quick=args.quick),
                   head_to_head=[])

    def uniform(*shape):
        return dict(kind="uniform", shape=list(shape), seed=107)

    if args.quick:
        cases = [(f"noise_{d}d", uniform(*([s] * d))) for d, s in enumerate((64, 16, 8, 5), 1)]
    else:
        p128, p256 = ensure_bonsai_samples(args.sample_dir)
        cases = [("noise_1d", uniform(1_000_000)), ("noise_2d", uniform(1024, 1024)),
                 ("bonsai128", dict(kind="file", path=str(p128))), ("noise_4d", uniform(*([20] * 4)))]
        if args.large:
            cases = [("bonsai256", dict(kind="file", path=str(p256)))]
            results["settings"].update(warmup=0, runs=0)
    for name, spec in cases:
        for c in ("V", "T"):
            row = compare(name, spec, c, runs, flash=args.flash, large=name == "bonsai256", quick=args.quick)
            results["head_to_head"].append(row)
    if args.extras:
        import cripser
        results.update(options_matrix={}, representatives=[], euler_curve=[], zigzag=[], thread_scaling={})
        for label, spec, c in [("noise_4096_2d", uniform(4096, 4096), "V"),
                               ("bonsai_256_3d_V", dict(kind="file", path=str(p256)), "V"),
                               ("bonsai_256_3d_T", dict(kind="file", path=str(p256)), "T"),
                               ("noise_128_3d", uniform(128, 128, 128), "V"),
                               ("noise_36_4d", uniform(36, 36, 36, 36), "V")]:
            x = make_array_local(spec)
            methods = {str(n): _method(x, str(n), c) for n in (1, 2, 4, 8, 0)}
            ref = methods["1"]().tobytes()
            for fn in methods.values():
                if fn().tobytes() != ref:
                    raise AssertionError(f"Output depends on worker count for {label}")
            del ref
            results["thread_scaling"][label] = _measure(methods, runs)
        # 3. Option matrix
        print("\n=== 3. Feature & Option Matrix ===")
        opt_datasets = [
            ("noise_1024_2d", {"kind": "uniform", "shape": [1024, 1024], "seed": 107}, 2),
            ("bonsai_128_3d", {"kind": "file", "path": str(p128)}, 3),
            ("noise_96_3d", {"kind": "uniform", "shape": [96, 96, 96], "seed": 107}, 3),
            ("noise_20_4d", {"kind": "uniform", "shape": [20, 20, 20, 20], "seed": 107}, 4),
        ]
        opt_configs = [
            ("default", {}),
            ("maxdim_0", {"maxdim": 0}),
            ("top_dim", {"top_dim": True}),
            ("periodic", {"periodic": True}),
            ("coeff_3", {"coeff": 3}),
            ("coeff_65521", {"coeff": 65521}),
            ("critical_false", {"critical": False, "n_threads": 1}),
        ]
        for dname, spec, ndim in opt_datasets:
            results["options_matrix"][dname] = {}
            for oname, kw in opt_configs:
                if ndim == 2 and oname in {"coeff_3", "coeff_65521", "critical_false"}:
                    continue
                extra = dict(kw)
                if oname == "periodic":
                    extra["maxdim"] = ndim
                x = make_array_local(spec)
                fn = _method(x, "options", "V", **extra)
                fn()
                entry = _measure({oname: fn}, runs)[oname]
                mem = _peak(spec, "options", "V", **extra)
                entry.update(peak_rss_mib=mem["peak_rss_mib"], intervals=mem["rows"])
                results["options_matrix"][dname][oname] = entry
                print(f"  {dname:15s} {oname:15s}: {entry['median_ms']:.1f} ms / {entry['peak_rss_mib']:.0f} MiB ({entry['intervals']} bars)")

        # 4. Representative cycles
        print("\n=== 4. Representative Cycles ===")
        rep_specs = [
            ("grf_1024_2d", {"kind": "grf", "shape": [1024, 1024], "sigma": 3.0, "seed": 107}),
            ("grf_96_3d", {"kind": "grf", "shape": [96, 96, 96], "sigma": 3.0, "seed": 107}),
            ("noise_10_4d", {"kind": "uniform", "shape": [10, 10, 10, 10], "seed": 107}),
        ]
        for label, spec in rep_specs:
            arr = make_array_local(spec)
            t_only, t_rep = [], []
            cripser.compute_ph(arr, maxdim=arr.ndim - 1)
            pairs, cycles = cripser.compute_ph(arr, maxdim=arr.ndim - 1, representatives=True)
            total_cells = int(sum(len(cy) for cy in cycles))
            for _ in range(runs):
                t0 = time.perf_counter()
                cripser.compute_ph(arr, maxdim=arr.ndim - 1)
                t_only.append((time.perf_counter() - t0) * 1000.0)
                t0 = time.perf_counter()
                cripser.compute_ph(arr, maxdim=arr.ndim - 1, representatives=True)
                t_rep.append((time.perf_counter() - t0) * 1000.0)
            entry = {
                "dataset": label,
                "shape": list(arr.shape),
                "intervals": int(len(pairs)),
                "cells_in_cycles": total_cells,
                "intervals_only_ms": round(median(t_only), 2),
                "with_cycles_ms": round(median(t_rep), 2),
            }
            results["representatives"].append(entry)
            print(f"  {label:12s}: only={entry['intervals_only_ms']:.1f} ms  rep={entry['with_cycles_ms']:.1f} ms  cells={total_cells:,}")

        # 5. Euler characteristic curve
        print("\n=== 5. Euler Curve ===")
        for label, spec in [
            ("noise_1024_2d", {"kind": "uniform", "shape": [1024, 1024], "seed": 107}),
            ("bonsai_128_3d", {"kind": "file", "path": str(p128)}),
            ("bonsai_256_3d", {"kind": "file", "path": str(p256)}),
        ]:
            arr = make_array_local(spec)
            cripser.euler_curve(arr)
            times_ms = []
            for _ in range(runs):
                t0 = time.perf_counter()
                cripser.euler_curve(arr)
                times_ms.append((time.perf_counter() - t0) * 1000.0)
            entry = {"dataset": label, "shape": list(arr.shape), "median_ms": round(median(times_ms), 2)}
            results["euler_curve"].append(entry)
            print(f"  {label:15s}: {entry['median_ms']:.2f} ms")

        # 6. Zigzag persistence (2D frames run F_2; 3D frames run F_2 and F_3)
        print("\n=== 6. Zigzag Persistence ===")
        from cripser import datasets
        zz_specs = [
            ("smooth_100x256x256", datasets.gaussian_random_field((100, 256, 256), sigma=4.0, seed=0) > 0, [2]),
            ("smooth_16x64x64x64", datasets.gaussian_random_field((16, 64, 64, 64), sigma=4.0, seed=0) > 0, [2, 3]),
        ]
        for label, masks, coeffs in zz_specs:
            masks = np.ascontiguousarray(masks, dtype=bool)
            for p in coeffs:
                zz = cripser.compute_zigzag(masks, coeff=p)
                times_ms = []
                for _ in range(3):
                    t0 = time.perf_counter()
                    zz = cripser.compute_zigzag(masks, coeff=p)
                    times_ms.append((time.perf_counter() - t0) * 1000.0)
                entry = {
                    "dataset": label,
                    "shape": list(masks.shape),
                    "coeff": p,
                    "intervals": int(len(zz)),
                    "median_ms": round(median(times_ms), 2),
                }
                results["zigzag"].append(entry)
                print(f"  {label:20s} F_{p}: {entry['median_ms']:.1f} ms ({entry['intervals']} bars)")

        # 7. Coefficient-field comparison on 64^3 uniform noise
        print("\n=== 7. Coefficient-Field Check (64^3 uniform noise) ===")
        arr64 = np.random.default_rng(107).random((64, 64, 64), dtype=np.float64)
        ph2 = cripser.compute_ph(arr64, filtration="V", maxdim=2, coeff=2)
        ph3 = cripser.compute_ph(arr64, filtration="V", maxdim=2, coeff=3)
        ph_large = cripser.compute_ph(arr64, filtration="V", maxdim=2, coeff=65521)

        def h1_sorted(ph):
            h = ph[ph[:, 0] == 1][:, 1:3]
            return h[np.lexsort(h.T)]

        h2, h3, hl = h1_sorted(ph2), h1_sorted(ph3), h1_sorted(ph_large)
        c2 = Counter(map(tuple, h2.tolist()))
        c3 = Counter(map(tuple, h3.tolist()))
        cl = Counter(map(tuple, hl.tolist()))
        results["coeff_diff_64_cubed"] = {
            "h1_bars_f2": int(len(h2)),
            "h1_bars_f3": int(len(h3)),
            "h1_bars_f65521": int(len(hl)),
            "bars_only_in_f2_vs_f3": sum((c2 - c3).values()),
            "bars_only_in_f3_vs_f2": sum((c3 - c2).values()),
            "bars_only_in_f3_vs_f65521": sum((c3 - cl).values()),
            "bars_only_in_f65521_vs_f3": sum((cl - c3).values()),
        }
        print("  ", results["coeff_diff_64_cubed"])

    args.out.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\nSaved results to {args.out}")


if __name__ == "__main__":
    main()
