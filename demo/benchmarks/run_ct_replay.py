# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""Repeat the validation-selected spleen CT replay in fresh processes.

python -X utf8 -m demo.benchmarks.run_ct_replay --archive Task09_Spleen.tar --out replay.json
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
from statistics import median
import subprocess
import sys

import numpy as np
import torch

from . import run_spleen as spleen
from .run_core_benchmarks import peak_rss_mib


METHODS = ("cripser_one", "gudhi")


def _pack(**arrays):
    # Only anonymous pipes carry predictions, targets and gradients.
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def _worker(method, device, repeat):
    torch.set_num_threads(1)
    with np.load(io.BytesIO(sys.stdin.buffer.read()), allow_pickle=False) as data:
        maps = torch.from_numpy(data["maps"]).to(device)
        targets = torch.from_numpy(data["targets"])
    fn = (spleen.TopologicalLoss(spatial_dims=3, filtration="T", n_threads=1)
          if method == "cripser_one" else spleen.GudhiTopologicalLoss(spatial_dims=3))
    n = len(maps)
    timings = [[] for _ in range(n)]
    losses = [None] * n
    gradients = [None] * n
    peaks = []
    # Across two repeats each of the six scans starts one timed sweep.
    for sweep in range(-1, spleen.REPEATS):
        first = (repeat * spleen.REPEATS + sweep) % n
        for offset in range(n):
            i = (first + offset) % n
            ms, extra, value, grad = spleen._measure(fn, maps[i:i+1], targets[i:i+1])
            if sweep >= 0:
                timings[i].append(ms)
                if extra is not None:
                    peaks.append(extra)
                if losses[i] != value or not torch.equal(gradients[i], grad):
                    raise ValueError(f"Unstable loss or gradient for {method} on scan {i}")
            else:
                losses[i], gradients[i] = value, grad
    medians = list(map(median, timings))
    stats = dict(timings_ms=timings, case_median_ms=medians, median_ms=median(medians),
                 peak_rss_mib=peak_rss_mib(), peak_extra_allocated_bytes=max(peaks, default=None),
                 loss=losses)
    sys.stdout.buffer.write(_pack(stats=json.dumps(stats, allow_nan=False),
                                  gradients=torch.cat(gradients).numpy()))


def _repeat(payload, device, repeat):
    order = METHODS if repeat % 2 == 0 else METHODS[::-1]
    methods, gradients = {}, {}
    for name in order:
        cmd = [sys.executable, "-X", "utf8", "-m", "demo.benchmarks.run_ct_replay",
               "--worker", name, str(device), str(repeat)]
        output = subprocess.check_output(cmd, input=payload, cwd=Path(__file__).resolve().parents[2])
        with np.load(io.BytesIO(output), allow_pickle=False) as data:
            methods[name] = json.loads(data["stats"].item())
            gradients[name] = data["gradients"]
    cr, gh = (methods[k] for k in METHODS)
    np.testing.assert_allclose(cr["loss"], gh["loss"], rtol=1e-5, atol=1e-6)
    diff = np.abs(gradients["cripser_one"] - gradients["gudhi"])
    if not np.isfinite(diff).all():
        raise ValueError("Nonfinite input gradient")
    flat = diff.reshape(len(diff), -1)
    return {
        "repeat": repeat + 1, "order": order, "methods": methods,
        "ratio_of_medians": gh["median_ms"] / cr["median_ms"],
        "loss_abs_diff": np.abs(np.subtract(cr["loss"], gh["loss"])).tolist(),
        "gradient_max_abs_diff": flat.max(axis=1).tolist(),
        "gradient_voxels_diff_gt_1e-6": (flat > 1e-6).sum(axis=1).tolist(),
    }


def replay(maps, targets, device, repeats):
    payload = _pack(maps=maps.numpy(), targets=targets.numpy())
    runs = []
    for repeat in range(repeats):
        run = _repeat(payload, device, repeat)
        runs.append(run)
        print(f"Repeat {repeat + 1}: {run['ratio_of_medians']:.2f} GUDHI / CR", flush=True)
    medians = {k: median(r["methods"][k]["median_ms"] for r in runs) for k in METHODS}
    return dict(prediction_sha256=[hashlib.sha256(p.numpy().tobytes()).hexdigest() for p in maps],
                repeats=repeats, warmup=1, paired_runs=spleen.REPEATS, maps_per_call=1,
                torch_num_threads=1, cripser_n_threads=1, runs=runs, median_ms=medians,
                ratio_of_medians=medians["gudhi"] / medians["cripser_one"],
                max_loss_abs_diff=max(max(r["loss_abs_diff"]) for r in runs),
                max_gradient_abs_diff=max(max(r["gradient_max_abs_diff"]) for r in runs))


def _selected_maps(archive, device):
    data, _ = spleen.load_cases(archive)
    model, checkpoints, _ = spleen.train(data["train"], data["validation"], device)
    epoch, state = checkpoints["validation_best"]
    model.load_state_dict(state)
    model.eval()
    x, y = data["test"]
    targets = spleen.cached_mask_betti(y, 3)
    reference = torch.tensor([spleen._gudhi_mask_betti(m[0].bool().numpy()) for m in y])
    torch.testing.assert_close(targets[:, 0], reference)
    with torch.no_grad():
        maps = model(x.to(device)).sigmoid().cpu()
    return epoch, maps, targets


def main():
    if sys.argv[1:2] == ["--worker"]:
        _worker(sys.argv[2], sys.argv[3], int(sys.argv[4]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()
    if args.repeats < 2 or args.repeats % 2:
        parser.error("Use an even number of repeats to balance the method order")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    system = spleen.benchmark_provenance()
    system.update(device=device.type, nibabel=spleen.nib.__version__)
    for name, path in (("spleen", spleen.__file__), ("replay", __file__)):
        source = Path(path).read_text(encoding="utf-8").encode("utf-8")
        system[name + "_script_sha256"] = hashlib.sha256(source).hexdigest()
    epoch, maps, targets = _selected_maps(args.archive, device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    results = replay(maps, targets, device, args.repeats)
    results.update(system=system, dataset="MSD Task09_Spleen", archive_sha256=spleen.ARCHIVE_SHA256,
                   seed=spleen.SEED, checkpoint="validation_best", epoch=epoch, shape=spleen.SHAPE)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
