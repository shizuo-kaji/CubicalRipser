# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""Compare two differentiable cubical persistence layers on CPU.

Use Python 3.12 with torch-topological==0.1.9 and gudhi==3.11.0.
python -m demo.benchmarks.run_layer --out layer.json

Each call includes persistence, selection of finite intervals, the sum of
squared lifetimes over all degrees and its gradient with respect to the map.
"""

from __future__ import annotations

import argparse
import hashlib
from importlib import metadata
import json
from pathlib import Path
from statistics import median
import time

import numpy as np
import torch
from torch_topological.nn import CubicalComplex

from cripser.torch import compute_ph
from .run_ml_benchmarks import benchmark_provenance


def _cripser(x):
    # CubicalComplex calls GUDHI's persistence() with its default field F_11.
    table = compute_ph(x, filtration="T", coeff=11, maxdim=x.ndim - 1, n_threads=1)
    finite = torch.isfinite(table[:, 2])
    return [table[finite & (table[:, 0] == k), 1:3] for k in range(x.ndim)]


def _step(diagrams, x):
    loss = sum((d[:, 1] - d[:, 0]).square().sum() for d in diagrams)
    gradient, = torch.autograd.grad(loss, x)
    return loss.detach(), gradient


def _sorted(diagram):
    a = diagram.detach().numpy()
    return a[np.lexsort((a[:, 1], a[:, 0]))]


def compare(shape, seed, runs):
    # For equal sides, passing a C-order flat array to GUDHI in Fortran
    # order merely reverses the spatial axes in torch-topological 0.1.9.
    values = np.random.default_rng(seed).random(shape)
    if len(set(shape)) != 1 or np.unique(values).size != values.size:
        raise ValueError("Expected a square or cube with distinct entries")
    x = torch.from_numpy(values).requires_grad_()
    layer = CubicalComplex(dim=x.ndim)

    def torch_topological(x, check=False):
        diagrams = [p.diagram for p in layer(x)]
        # On a full box only H0 has an essential interval. The layer appends
        # it with an artificial death at max(x). Finite deaths can equal it.
        if check:
            torch.testing.assert_close(diagrams[0][-1], torch.stack((x.min(), x.max())),
                                       atol=0, rtol=0)
        diagrams[0] = diagrams[0][:-1]
        return diagrams

    # One untimed forward and backward pass per method also checks equivalence.
    a, b = _cripser(x), torch_topological(x, check=True)
    if len(a) != len(b):
        raise AssertionError("Different numbers of homology degrees")
    for left, right in zip(a, b):
        np.testing.assert_array_equal(_sorted(left), _sorted(right))
    va, ga = _step(a, x)
    vb, gb = _step(b, x)
    torch.testing.assert_close(va, vb, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(ga, gb, rtol=1e-12, atol=1e-12)

    methods = [("cripser", _cripser), ("torch_topological", torch_topological)]
    elapsed = {name: [] for name, _ in methods}
    for i in range(runs):
        for name, method in (methods if i % 2 == 0 else reversed(methods)):
            start = time.perf_counter()
            _step(method(x), x)
            elapsed[name].append((time.perf_counter() - start) * 1000)
    medians = {k: median(v) for k, v in elapsed.items()}
    return {
        "shape": shape, "seed": seed, "finite_counts": [len(d) for d in a],
        "finite_diagrams_equal": True, "loss": {"cripser": va.item(), "torch_topological": vb.item()},
        "loss_abs_diff": (va - vb).abs().item(), "gradient_max_abs_diff": (ga - gb).abs().max().item(),
        "elapsed_ms": elapsed, "median_ms": medians,
        "ratio_of_medians": medians["torch_topological"] / medians["cripser"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=6)
    parser.add_argument("--quick", action="store_true", help="Use smaller maps")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    torch.set_num_threads(1)
    system = benchmark_provenance()
    source = Path(__file__).read_text(encoding="utf-8").encode("utf-8")
    system.update(device="cpu", torch_topological=metadata.version("torch-topological"),
                  layer_script_sha256=hashlib.sha256(source).hexdigest())
    shapes = [(16, 16), (8, 8, 8)] if args.quick else [(64, 64), (32, 32, 32)]
    payload = {
        "system": system, "quick": args.quick, "filtration": "T", "coeff": 11, "dtype": "float64",
        "loss": "sum of squared finite lifetimes", "warmup": 1, "paired_runs": args.runs,
        # The two planar sweeps can run concurrently even with n_threads=1.
        "torch_num_threads": torch.get_num_threads(), "cripser_n_threads": 1,
        "cases": [compare(shape, seed, args.runs) for seed, shape in enumerate(shapes, start=17)],
    }
    for case in payload["cases"]:
        print(f"{case['shape']}: {case['median_ms']} ms per forward and backward pass")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
