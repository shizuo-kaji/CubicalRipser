# Benchmark Suite

Self-contained scripts that reproduce the core persistent homology benchmarks,
PyTorch training step throughput, variable-topology 2D/3D segmentation
experiments, and figures for CubicalRipser.

## Requirements

Install CubicalRipser from source (or wheel) together with the optional
benchmark dependencies:

```bash
python -m pip install gudhi scikit-learn POT scipy matplotlib torch
```

GPU U-Net step timing uses CUDA-enabled PyTorch (falling back to CPU if CUDA
is unavailable).

The `bonsai` CT volume is downloaded automatically on first use via
`cripser.datasets.fetch("bonsai")` (cached with SHA-512 verification) and
saved under `--sample-dir` (default: `sample/`).

## Commands

Run from the repository root:

```bash
# 1. Core CPU benchmarks (vs. GUDHI CubicalComplex & CubicalPersistence,
#    critical=False ablation, thread scaling, options, cycles, Euler, zigzag,
#    and F_2/F_3/F_65521 comparison on 64^3 noise).
python -X utf8 demo/benchmarks/run_core_benchmarks.py \
  --out benchmark_results/core_benchmarks.json

# 2. Controlled PyTorch verification (tie-free & tied inputs), GPU U-Net step
#    latency (per-method model/optimizer reset), and 5-seed 2D/3D segmentation
#    (identical precomputed minibatch permutations across methods).
python -X utf8 demo/benchmarks/run_ml_benchmarks.py \
  --out benchmark_results/ml_benchmarks.json

# 3. Generate Figure 1 and Figure 2 as vector PDFs.
python -X utf8 demo/benchmarks/make_figures.py \
  --core-json benchmark_results/core_benchmarks.json \
  --ml-json benchmark_results/ml_benchmarks.json \
  --out-dir benchmark_results/figures
```

Pass `--quick` to `run_core_benchmarks.py` for a shorter smoke run, or
`--seeds 0` to `run_ml_benchmarks.py` for a quick single-seed check.

## Notes on fairness and determinism

- Core CPU timings run in isolated subprocesses (median of 5 calls after 1
  warm-up; single un-warmed call for the slowest large-volume baselines,
  explicitly marked in the JSON output with `runs` and `warmup`).
- `gudhi.sklearn.CubicalPersistence` is evaluated on all applicable 1D--4D
  inputs alongside `gudhi.CubicalComplex`.
- Single-call peak RSS (working set on Windows, `ru_maxrss` on Linux/macOS) is
  measured in a dedicated subprocess.
- GPU U-Net step latency reloads the exact same initial model state and creates
  a fresh Adam optimizer for every method so all methods start from identical
  initial weights and a fresh Adam optimizer.
- Segmentation fine-tuning precomputes one minibatch permutation schedule per
  seed and shares it across all losses.
