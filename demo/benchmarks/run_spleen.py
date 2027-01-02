# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""Replay fixed 3D U-Net predictions from the Medical Segmentation Decathlon.

Use the original Task09_Spleen.tar (Memorial Sloan Kettering Cancer Center,
CC BY-SA 4.0, https://medicaldecathlon.com/). Only the 41 labeled training
cases enter the experiment. Test cases below refer to an internal hold-out.

python -m demo.benchmarks.run_spleen --archive Task09_Spleen.tar --out spleen.json
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
from statistics import mean, median
import tarfile
import time

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

from .run_ml_benchmarks import (
    GudhiTopologicalLoss, SmallUNet3D, TopologicalLoss, _gudhi_mask_betti,
    _sync, bce_dice_loss, benchmark_provenance, cached_mask_betti,
)


ARCHIVE_SHA256 = "dfeba347daae4fb08c38f4d243ab606b28b91b206ffc445ec55c35489fa65e60"
SEED = 107
SHAPE = (48, 48, 48)
EPOCHS = 30
BATCH = 4
LR = 0.002
REPEATS = 3


def _volume(archive, case, label):
    folder = "labelsTr" if label else "imagesTr"
    member = archive.getmember(f"Task09_Spleen/{folder}/spleen_{case}.nii.gz")
    if not member.isfile():
        raise ValueError(f"Expected a regular file for {folder} case {case}")
    with archive.extractfile(member) as raw, gzip.GzipFile(fileobj=raw) as stream:
        image = nib.Nifti1Image.from_stream(stream)
        data = torch.from_numpy(image.get_fdata(dtype=np.float32, caching="unchanged"))[None, None]
    if label:
        output = F.interpolate(data, size=SHAPE, mode="nearest-exact")
    else:
        data.clamp_(-125, 275).add_(125).div_(400)
        output = F.interpolate(data, size=SHAPE, mode="trilinear", align_corners=False)
    return output[0], image.shape, image.affine


def load_cases(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Expected the original MSD Task09_Spleen.tar")

    with tarfile.open(path, "r:") as archive:
        ids = sorted(int(m[1]) for name in archive.getnames()
                     if (m := re.fullmatch(r"Task09_Spleen/imagesTr/spleen_(\d+)\.nii\.gz", name)))
        if len(ids) != 41 or len(set(ids)) != 41:
            raise ValueError("Expected 41 distinct training cases")
        order = np.random.default_rng(SEED).permutation(ids).tolist()
        splits = {"train": order[:29], "validation": order[29:35], "test": order[35:]}
        data = {}
        for split, cases in splits.items():
            images, masks = [], []
            for case in cases:
                x, shape, affine = _volume(archive, case, False)
                y, label_shape, label_affine = _volume(archive, case, True)
                if shape != label_shape or not np.allclose(affine, label_affine):
                    raise ValueError(f"Misaligned CT and label for case {case}")
                images.append(x)
                masks.append(y)
            data[split] = torch.stack(images), torch.stack(masks)
    return data, splits


def _dice(p, target):
    pred = (p > 0.5).flatten(1)
    truth = target.flatten(1)
    return (2 * (pred * truth).sum(1) + 1e-6) / (pred.sum(1) + truth.sum(1) + 1e-6)


def _snapshot(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def train(train_data, validation_data, device):
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model = SmallUNet3D().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    x, y = train_data
    x_val, y_val = (t.to(device) for t in validation_data)
    checkpoints = {"initial": (0, _snapshot(model))}
    history = []
    best = -1
    generator = torch.Generator().manual_seed(SEED)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for idx in torch.randperm(len(x), generator=generator).split(BATCH):
            opt.zero_grad(set_to_none=True)
            loss = bce_dice_loss(model(x[idx].to(device)), y[idx].to(device))
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            score = _dice(model(x_val).sigmoid(), y_val).mean().item()
        history.append(score)
        if epoch == EPOCHS // 2:
            checkpoints["midpoint"] = epoch, _snapshot(model)
        if score > best:
            best = score
            checkpoints["validation_best"] = epoch, _snapshot(model)
        print(f"Epoch {epoch}: validation Dice {score:.4f}", flush=True)
    peak = torch.cuda.max_memory_allocated() if device.type == "cuda" else None
    return model, checkpoints, {"validation_dice": history, "peak_allocated_bytes": peak}


def _measure(fn, prediction, target):
    # Exclude the model, label processing and creation of the leaf tensor.
    # Include both device transfers needed to differentiate w.r.t. the input.
    p = prediction.detach().requires_grad_()
    cuda = p.device.type == "cuda"
    _sync(p.device)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
    start = time.perf_counter()
    loss = fn(p, target_betti=target)
    grad, = torch.autograd.grad(loss, p)
    _sync(p.device)
    elapsed_ms = 1000 * (time.perf_counter() - start)
    extra = torch.cuda.max_memory_allocated() - base if cuda else None
    return elapsed_ms, extra, loss.item(), grad.cpu()


def replay_case(prediction, target, start_order):
    methods = [
        ("cripser", TopologicalLoss(spatial_dims=3, filtration="T")),
        ("cripser_one", TopologicalLoss(spatial_dims=3, filtration="T", n_threads=1)),
        ("gudhi", GudhiTopologicalLoss(spatial_dims=3)),
    ]
    timings = {name: [] for name, _ in methods}
    peaks = {name: [] for name, _ in methods}
    values, gradients = {}, {}
    for r in range(REPEATS + 1):
        first = (r + start_order) % len(methods)
        order = methods[first:] + methods[:first]
        for name, fn in order:
            elapsed, extra, value, grad = _measure(fn, prediction, target)
            if r:  # Discard one warm-up per implementation.
                timings[name].append(elapsed)
                if extra is not None:
                    peaks[name].append(extra)
            values[name], gradients[name] = value, grad
    torch.testing.assert_close(gradients["cripser"], gradients["cripser_one"])
    np.testing.assert_equal(values["cripser"], values["cripser_one"])
    np.testing.assert_allclose(values["cripser"], values["gudhi"], rtol=1e-5, atol=1e-6)
    diff = (gradients["cripser"] - gradients["gudhi"]).abs()
    if not torch.isfinite(diff).all():
        raise ValueError("Nonfinite input gradient")
    p = prediction.detach().cpu()
    return {
        "prediction_sha256": hashlib.sha256(p.numpy().tobytes()).hexdigest(),
        "duplicate_fraction": 1 - p.unique().numel() / p.numel(),
        "loss": values, "loss_abs_diff": abs(values["cripser"] - values["gudhi"]),
        "gradient_max_abs_diff": diff.max().item(), "gradient_l1_diff": diff.sum().item(),
        "gradient_voxels_diff_gt_1e-6": int((diff > 1e-6).sum()),
        "timings_ms": timings, "median_ms": {k: median(v) for k, v in timings.items()},
        "peak_extra_allocated_bytes": {k: max(v, default=None) for k, v in peaks.items()},
    }


def evaluate(probabilities, labels, ids, targets):
    dice = _dice(probabilities.cpu(), labels)
    predicted = cached_mask_betti(probabilities > 0.5, 3)
    cases = []
    for i, case in enumerate(ids):
        row = replay_case(probabilities[i:i+1], targets[i:i+1], i)
        row.update(case=case, dice=dice[i].item(), true_betti=targets[i, 0].tolist(),
                   predicted_betti=predicted[i, 0].tolist(),
                   betti_l1=int((predicted[i] - targets[i]).abs().sum()))
        cases.append(row)
    medians = {k: median(r["median_ms"][k] for r in cases) for k in ("cripser", "cripser_one", "gudhi")}
    return {
        "cases": cases, "mean_dice": dice.mean().item(),
        "mean_betti_l1": mean(r["betti_l1"] for r in cases),
        "median_case_ms": medians,
        "ratio_of_medians": medians["gudhi"] / medians["cripser"],
        "max_loss_abs_diff": max(r["loss_abs_diff"] for r in cases),
        "max_gradient_abs_diff": max(r["gradient_max_abs_diff"] for r in cases),
        "mean_duplicate_fraction": mean(r["duplicate_fraction"] for r in cases),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    system = benchmark_provenance()
    source = Path(__file__).read_text(encoding="utf-8").encode("utf-8")
    system.update(device=device.type, nibabel=nib.__version__,
                  spleen_script_sha256=hashlib.sha256(source).hexdigest())
    data, splits = load_cases(args.archive)
    model, checkpoints, history = train(data["train"], data["validation"], device)
    x, y = data["test"]
    targets = cached_mask_betti(y, 3)
    reference = torch.tensor([_gudhi_mask_betti(mask[0].bool().numpy()) for mask in y])
    torch.testing.assert_close(targets[:, 0], reference)
    payload = {
        "system": system, "dataset": "MSD Task09_Spleen", "archive_sha256": ARCHIVE_SHA256,
        "splits": splits, "seed": SEED, "shape": SHAPE, "window_hu": [-125, 275],
        "resampling": ["trilinear", "nearest-exact"], "optimizer": "Adam",
        "epochs": EPOCHS, "batch_size": BATCH, "lr": LR, "training": history,
        "native_threads": {"cripser": 0, "cripser_one": 1}, "maps_per_call": 1,
        "targets_verified": True, "warmup": 1, "paired_runs": REPEATS, "checkpoints": {},
    }
    for name, (epoch, state) in checkpoints.items():
        model.load_state_dict(state)
        model.eval()
        with torch.no_grad():
            probabilities = model(x.to(device)).sigmoid()
        results = evaluate(probabilities, y, splits["test"], targets)
        payload["checkpoints"][name] = {"epoch": epoch, **results}
        print(f"{name} ({epoch}): {results['median_case_ms']} ms per case", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
