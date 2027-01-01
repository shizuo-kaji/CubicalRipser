# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""Reproducible core persistent homology benchmarks for CubicalRipser.

Measures:
  1. Head-to-head speed and single-call peak RSS across 1D-4D inputs against
     both GUDHI interfaces (`CubicalComplex` and `sklearn.CubicalPersistence`)
     and single-threaded `critical=False` (3D/4D), verifying exact multiset
     equality of sorted persistence intervals.
  2. Multi-core thread scaling (interleaved rounds) with output-array equality
     verification (`np.testing.assert_array_equal`) and `critical=True` vs.
     `critical=False` equality checks.
  3. Option matrix (`maxdim=0`, `top_dim`, `periodic`, `coeff=3/65521`,
     `critical=False`), representative cycles, streaming Euler curve,
     cubical FastZigzag (F_2 and F_3), and 64^3 coefficient comparison.

Usage:
  python -X utf8 demo/benchmarks/run_core_benchmarks.py --out results/core.json
"""

from __future__ import annotations

import argparse
from collections import Counter
import datetime
import hashlib
import json
import os
import platform
from statistics import median
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]

WORKER_SCRIPT = r'''
import ctypes
from ctypes import wintypes
import json
from statistics import median
import sys
import time
import numpy as np

def peak_rss_mib() -> float:
    if sys.platform == "win32":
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

def make_array(spec):
    kind = spec["kind"]
    if kind == "file":
        return np.ascontiguousarray(np.load(spec["path"]), dtype=np.float64)
    if kind == "uniform":
        return np.random.default_rng(spec["seed"]).random(tuple(spec["shape"]), dtype=np.float64)
    if kind == "grf":
        from cripser import datasets
        return np.ascontiguousarray(
            datasets.gaussian_random_field(tuple(spec["shape"]), sigma=spec["sigma"], seed=spec["seed"]),
            dtype=np.float64,
        )
    raise ValueError(f"Unknown kind: {kind}")

def run_method(arr, method, construction, extra_kwargs):
    cells = {"V": "vertices", "T": "top_dimensional_cells"}
    if method == "cripser_all":
        import cripser
        ph = cripser.compute_ph(arr, filtration=construction, maxdim=arr.ndim - 1,
                                n_threads=0, critical=True, **extra_kwargs)
        return cripser.to_gudhi_diagrams(ph, maxdim=arr.ndim - 1)
    if method == "cripser_1t":
        import cripser
        ph = cripser.compute_ph(arr, filtration=construction, maxdim=arr.ndim - 1,
                                n_threads=1, critical=True, **extra_kwargs)
        return cripser.to_gudhi_diagrams(ph, maxdim=arr.ndim - 1)
    if method == "cripser_nocrit":
        import cripser
        ph = cripser.compute_ph(arr, filtration=construction, maxdim=arr.ndim - 1,
                                n_threads=1, critical=False, **extra_kwargs)
        return cripser.to_gudhi_diagrams(ph, maxdim=arr.ndim - 1)
    if method == "cripser_opt":
        import cripser
        kw = dict(extra_kwargs)
        maxdim = kw.pop("maxdim", arr.ndim - 1)
        return cripser.compute_ph(arr, filtration=construction, maxdim=maxdim, **kw)
    if method == "gudhi_cc":
        import gudhi
        cc = gudhi.CubicalComplex(**{cells[construction]: arr})
        cc.compute_persistence(homology_coeff_field=2, min_persistence=0)
        return [cc.persistence_intervals_in_dimension(k) for k in range(arr.ndim)]
    if method == "gudhi_sk":
        from gudhi.sklearn.cubical_persistence import CubicalPersistence
        tr = CubicalPersistence(
            list(range(arr.ndim)),
            input_type=cells[construction],
            homology_coeff_field=2,
            min_persistence=0,
        )
        return tr.fit_transform([arr])[0]
    raise ValueError(f"Unknown method: {method}")

def main():
    cfg = json.loads(sys.argv[1])
    arr = make_array(cfg["spec"])
    method = cfg["method"]
    construction = cfg["construction"]
    mode = cfg["mode"]
    extra = cfg.get("kwargs", {})

    if mode == "mem":
        res = run_method(arr, method, construction, extra)
        mem = peak_rss_mib()
        counts = [len(d) for d in res] if isinstance(res, list) else [int(len(res))]
        print(json.dumps({"peak_rss_mib": mem, "counts": counts}))
        return

    if mode == "time":
        warmup = cfg.get("warmup", 1)
        runs = cfg.get("runs", 5)
        for _ in range(warmup):
            res = run_method(arr, method, construction, extra)
        times_ms = []
        for _ in range(runs):
            t0 = time.perf_counter()
            res = run_method(arr, method, construction, extra)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        mem = peak_rss_mib()
        counts = [len(d) for d in res] if isinstance(res, list) else [int(len(res))]
        print(json.dumps({
            "median_ms": median(times_ms),
            "times_ms": times_ms,
            "warmup": warmup,
            "runs": runs,
            "peak_rss_mib": mem,
            "counts": counts,
        }))
        return

    if mode == "verify":
        import cripser
        ref = cripser.compute_ph(arr, filtration=construction, maxdim=arr.ndim - 1,
                                 n_threads=0, critical=True)
        ref_dgms = cripser.to_gudhi_diagrams(ref, maxdim=arr.ndim - 1)
        res = run_method(arr, method, construction, extra)
        if len(res) != len(ref_dgms):
            raise AssertionError(f"dim count mismatch: {len(res)} vs {len(ref_dgms)}")
        for k, (a, b) in enumerate(zip(ref_dgms, res)):
            a = np.reshape(a, (-1, 2))
            b = np.reshape(b, (-1, 2))
            if len(a) != len(b):
                raise AssertionError(f"dim {k} len mismatch: {len(a)} vs {len(b)}")
            if len(a):
                a = a[np.lexsort(a.T)]
                b = b[np.lexsort(b.T)]
                np.testing.assert_array_equal(a, b)
        print(json.dumps({"verified": True, "counts": [len(d) for d in ref_dgms]}))
        return

if __name__ == "__main__":
    main()
'''


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_bonsai_samples(sample_dir: Path) -> tuple[Path, Path]:
    sample_dir.mkdir(parents=True, exist_ok=True)
    p128 = sample_dir / "bonsai128.npy"
    p256 = sample_dir / "bonsai256.npy"
    if not p128.exists() or not p256.exists():
        from cripser import datasets
        vol = np.asarray(datasets.fetch("bonsai"))
        if not p256.exists():
            np.save(p256, np.ascontiguousarray(vol))
        if not p128.exists():
            np.save(p128, np.ascontiguousarray(vol[::2, ::2, ::2]))
    return p128, p256


def run_worker(worker_file: Path, cfg: dict, timeout_s: float = 240.0) -> dict:
    try:
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", str(worker_file), json.dumps(cfg)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "timeout_s": timeout_s, "runs": cfg.get("runs"), "warmup": cfg.get("warmup")}
    if proc.returncode != 0:
        return {
            "status": "error",
            "returncode": proc.returncode,
            "stderr": proc.stderr.strip()[-600:],
        }
    line = proc.stdout.strip().splitlines()[-1]
    data = json.loads(line)
    data["status"] = "ok"
    return data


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


def get_system_info(p128: Path, p256: Path) -> dict:
    import cripser
    import gudhi
    return {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "cripser": cripser.__version__,
        "gudhi": gudhi.__version__,
        "bonsai128_sha256": sha256_file(p128),
        "bonsai256_sha256": sha256_file(p256),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run core CubicalRipser benchmarks.")
    parser.add_argument("--out", type=Path, default=Path("benchmark_results/core_benchmarks.json"))
    parser.add_argument("--sample-dir", type=Path, default=REPO_ROOT / "sample")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    p128, p256 = ensure_bonsai_samples(args.sample_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    runs = 2 if args.quick else 5
    warmup = 1
    results: dict = {
        "system": get_system_info(p128, p256),
        "settings": {"warmup": warmup, "runs": runs, "seed": 107},
        "head_to_head": [],
        "thread_scaling": {},
        "options_matrix": {},
        "representatives": [],
        "euler_curve": [],
        "zigzag": [],
        "coeff_diff_64_cubed": {},
    }

    with tempfile.TemporaryDirectory() as td:
        worker_file = Path(td) / "worker.py"
        worker_file.write_text(WORKER_SCRIPT, encoding="utf-8")

        smoke = run_worker(worker_file, {
            "spec": {"kind": "uniform", "shape": [64, 64], "seed": 107},
            "method": "cripser_all", "construction": "V", "mode": "mem",
        })
        print("Smoke RSS check:", smoke)
        assert smoke["status"] == "ok" and 10.0 < smoke["peak_rss_mib"] < 2000.0

        # 1. Head-to-head vs GUDHI (both CubicalComplex and CubicalPersistence) + critical=False
        datasets_h2h = [
            ("noise_1M_1d", {"kind": "uniform", "shape": [1_000_000], "seed": 107}, ["V", "T"], False, 120),
            ("noise_1024_2d", {"kind": "uniform", "shape": [1024, 1024], "seed": 107}, ["V", "T"], False, 120),
            ("noise_4096_2d", {"kind": "uniform", "shape": [4096, 4096], "seed": 107}, ["V", "T"], False, 150),
            ("grf_4096_2d", {"kind": "grf", "shape": [4096, 4096], "sigma": 3.0, "seed": 107}, ["V", "T"], False, 150),
            ("bonsai_128_3d", {"kind": "file", "path": str(p128)}, ["V", "T"], True, 120),
            ("bonsai_256_3d", {"kind": "file", "path": str(p256)}, ["V", "T"], True, 180),
            ("noise_128_3d", {"kind": "uniform", "shape": [128, 128, 128], "seed": 107}, ["V", "T"], True, 180),
            ("noise_20_4d", {"kind": "uniform", "shape": [20, 20, 20, 20], "seed": 107}, ["V", "T"], True, 120),
            ("noise_36_4d", {"kind": "uniform", "shape": [36, 36, 36, 36], "seed": 107}, ["V", "T"], True, 180),
        ]

        print("\n=== 1. Head-to-Head vs GUDHI (CC & SK) & critical=False ===")
        for name, spec, constrs, has_nocrit, g_timeout in datasets_h2h:
            shape = spec.get("shape", [128, 128, 128] if "128" in name else [256, 256, 256])
            for c in constrs:
                methods = ["cripser_all", "cripser_1t"]
                if has_nocrit:
                    methods.append("cripser_nocrit")
                methods.extend(["gudhi_cc", "gudhi_sk"])

                row: dict = {"dataset": name, "shape": shape, "construction": c, "methods": {}}
                for m in methods:
                    to = g_timeout if m.startswith("gudhi") else 240.0
                    # Single un-warmed run for very slow cases so timeouts never mask single-call speed.
                    slow_gudhi_cc = (m == "gudhi_cc" and name in {"noise_4096_2d", "grf_4096_2d", "bonsai_256_3d", "noise_128_3d", "noise_36_4d"})
                    slow_gudhi_sk = (
                        m == "gudhi_sk"
                        and (
                            name in {"bonsai_256_3d", "noise_128_3d", "noise_36_4d"}
                            or (c == "V" and name in {"noise_4096_2d", "grf_4096_2d"})
                        )
                    )
                    slow_nocrit = (m == "cripser_nocrit" and name in {"noise_36_4d", "bonsai_256_3d"})
                    if slow_gudhi_cc or slow_gudhi_sk or slow_nocrit:
                        m_runs, m_warmup = 1, 0
                    else:
                        m_runs, m_warmup = runs, warmup

                    t_res = run_worker(worker_file, {
                        "spec": spec, "method": m, "construction": c,
                        "mode": "time", "warmup": m_warmup, "runs": m_runs,
                    }, timeout_s=to)
                    if t_res["status"] == "error":
                        raise RuntimeError(f"WORKER ERROR on {name} {c} {m} (time): {t_res}")
                    if t_res["status"] == "ok":
                        mem_res = run_worker(worker_file, {
                            "spec": spec, "method": m, "construction": c, "mode": "mem",
                        }, timeout_s=to)
                        if mem_res["status"] == "error":
                            raise RuntimeError(f"WORKER ERROR on {name} {c} {m} (mem): {mem_res}")
                        t_res["peak_rss_single_mib"] = mem_res.get("peak_rss_mib")
                        if m == "cripser_all":
                            t_res["verified"] = True
                        elif t_res["median_ms"] < 60_000 and not (m.startswith("gudhi") and name == "bonsai_256_3d"):
                            v_res = run_worker(worker_file, {
                                "spec": spec, "method": m, "construction": c, "mode": "verify",
                            }, timeout_s=to)
                            t_res["verified"] = v_res.get("verified", False)
                            if not t_res["verified"]:
                                raise RuntimeError(f"EXACTNESS MISMATCH on {name} {c} {m}: {v_res}")
                        elif m.startswith("gudhi") and name == "bonsai_256_3d":
                            # Per-degree bar counts are compared against cripser_all counts below.
                            ref_counts = row["methods"]["cripser_all"]["counts"]
                            t_res["counts_match"] = (t_res["counts"] == ref_counts)
                            t_res["verified"] = False
                            if not t_res["counts_match"]:
                                raise RuntimeError(
                                    f"COUNT MISMATCH on {name} {c} {m}: {t_res['counts']} vs {ref_counts}"
                                )
                    row["methods"][m] = t_res
                    if t_res["status"] == "ok":
                        tag = " (1r)" if (m_runs == 1 and m_warmup == 0) else ""
                        print(f"  {name:15s} {c} {m:15s}: {t_res['median_ms']:8.1f} ms / {t_res.get('peak_rss_single_mib', 0):6.0f} MiB{tag}")
                    else:
                        print(f"  {name:15s} {c} {m:15s}: {t_res['status']}")
                results["head_to_head"].append(row)

        # 2. Thread scaling (1..logical CPUs) + output equality
        import cripser
        print("\n=== 2. Thread Scaling & Deterministic Output Equality ===")
        max_cpus = os.cpu_count() or 8
        thread_counts = [t for t in [1, 2, 4, 8, 12, 16, 24] if t <= max_cpus]
        if max_cpus not in thread_counts:
            thread_counts.append(max_cpus)
        scaling_specs = [
            ("noise_4096_2d", {"kind": "uniform", "shape": [4096, 4096], "seed": 107}, "V"),
            ("bonsai_256_3d_V", {"kind": "file", "path": str(p256)}, "V"),
            ("bonsai_256_3d_T", {"kind": "file", "path": str(p256)}, "T"),
            ("noise_128_3d", {"kind": "uniform", "shape": [128, 128, 128], "seed": 107}, "V"),
            ("noise_36_4d", {"kind": "uniform", "shape": [36, 36, 36, 36], "seed": 107}, "V"),
        ]
        for label, spec, c in scaling_specs:
            arr = make_array_local(spec)
            ref = cripser.compute_ph(arr, filtration=c, maxdim=arr.ndim - 1,
                                     n_threads=1, critical=True, inf_cutoff=False)
            timings: dict[int, list[float]] = {t: [] for t in thread_counts}
            for r in range(runs):
                order = thread_counts if r % 2 == 0 else list(reversed(thread_counts))
                for t in order:
                    t0 = time.perf_counter()
                    ph = cripser.compute_ph(arr, filtration=c, maxdim=arr.ndim - 1,
                                            n_threads=t, critical=True, inf_cutoff=False)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    if r == 0:
                        np.testing.assert_array_equal(ph, ref)
                    timings[t].append(dt_ms)
            med_map = {str(t): round(median(timings[t]), 3) for t in thread_counts}
            results["thread_scaling"][label] = {
                "construction": c,
                "shape": list(arr.shape),
                "intervals": int(len(ref)),
                "identical_output_round0": True,
                "median_ms": med_map,
                "raw_ms": {str(t): [round(x, 3) for x in timings[t]] for t in thread_counts},
            }
            print(f"  {label:16s}: " + "  ".join(f"{t}t={med_map[str(t)]:.0f}ms" for t in thread_counts))

        crit_checks = {}
        for label, spec in [
            ("bonsai_128_3d", {"kind": "file", "path": str(p128)}),
            ("noise_20_4d", {"kind": "uniform", "shape": [20, 20, 20, 20], "seed": 107}),
        ]:
            arr = make_array_local(spec)
            for c in ["V", "T"]:
                a = cripser.compute_ph(arr, filtration=c, maxdim=arr.ndim - 1, n_threads=0, critical=True, inf_cutoff=False)
                b = cripser.compute_ph(arr, filtration=c, maxdim=arr.ndim - 1, n_threads=1, critical=False, inf_cutoff=False)
                np.testing.assert_array_equal(a, b)
                crit_checks[f"{label}_{c}"] = {"rows": int(len(a)), "identical_output": True}
        results["critical_vs_full_identical"] = crit_checks
        print("  critical=True vs critical=False identical:", crit_checks)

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
                t_res = run_worker(worker_file, {
                    "spec": spec, "method": "cripser_opt", "construction": "V",
                    "mode": "time", "warmup": warmup, "runs": runs, "kwargs": extra,
                }, timeout_s=120.0)
                if t_res["status"] != "ok":
                    raise RuntimeError(f"OPTION BENCHMARK FAILED on {dname} {oname} (time): {t_res}")
                m_res = run_worker(worker_file, {
                    "spec": spec, "method": "cripser_opt", "construction": "V",
                    "mode": "mem", "kwargs": extra,
                }, timeout_s=120.0)
                if m_res["status"] != "ok":
                    raise RuntimeError(f"OPTION BENCHMARK FAILED on {dname} {oname} (mem): {m_res}")
                entry = {
                    "median_ms": t_res.get("median_ms"),
                    "peak_rss_mib": m_res.get("peak_rss_mib"),
                    "intervals": m_res.get("counts", [None])[0],
                }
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
                for _ in range(3 if not args.quick else 1):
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
            "bars_differing_f2_vs_f3": int(sum((c2 - c3).values())),
            "bars_differing_f3_vs_f65521": int(sum((c3 - cl).values())),
        }
        print("  ", results["coeff_diff_64_cubed"])

    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved results to {args.out}")


if __name__ == "__main__":
    main()
