# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""Controlled PyTorch differentiable topology benchmarks for CubicalRipser.

Measures:
  1. Exactness verification of a GUDHI T-construction autograd baseline
     against `cripser.torch.TopologicalLoss(..., filtration="T")` on generic
     (tie-free) 2D/3D tensors (forward loss, gradients, and `gradcheck`), plus
     a tied constant 3x3 check documenting identical loss with distinct
     tie-broken endpoint subgradients.
  2. Controlled U-Net training step latency (2D and 3D). Each round starts
     from the pixel-only weights and buffers. Methods keep independent
     Adam states on identical inputs and masks. Pooled TopologicalLoss timings
     include either online mask processing or shared, precomputed Betti targets.
  3. Controlled 5-seed 2D (64^2) and 3D (32^3) variable-topology segmentation
     fine-tuning using identical precomputed minibatch permutations per seed.

Usage:
  python -X utf8 -m demo.benchmarks.run_ml_benchmarks --out results/ml.json
  python -X utf8 -m demo.benchmarks.run_ml_benchmarks --section step --quick
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime
import hashlib
from importlib import metadata
import json
import os
from statistics import mean, median, stdev
import subprocess
import sys
import time
from pathlib import Path

import gudhi
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import cripser
from cripser.torch import (
    LandscapeLoss,
    TopologicalLoss,
    WassersteinLoss,
    betti_numbers,
)


def benchmark_provenance() -> dict:
    """Record source identity and library versions without local paths."""
    root = Path(__file__).resolve().parents[2]
    info = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "cripser": cripser.__version__,
        "gudhi": gudhi.__version__,
        "source_digest": cripser._cripser._source_digest,
        "ml_script_sha256": hashlib.sha256(Path(__file__).read_text(encoding="utf-8").encode("utf-8")).hexdigest(),
    }
    for name in ("POT", "scipy"):
        try:
            info[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            info[name] = None
    if (root / ".git").exists():
        try:
            def git(*args):
                return subprocess.check_output(
                    ["git", *args], cwd=root, stderr=subprocess.DEVNULL, encoding="utf-8"
                ).strip()

            info["git_commit"] = git("rev-parse", "HEAD")
            info["git_dirty"] = bool(git("status", "--porcelain", "--untracked-files=no"))
        except (OSError, subprocess.CalledProcessError):
            pass
    return info


def cached_mask_betti(masks: torch.Tensor, spatial_dims: int) -> torch.Tensor:
    """Shared CPU targets for comparisons with fixed binary labels."""
    return betti_numbers(masks.cpu(), filtration="T", spatial_dims=spatial_dims)


def _f_to_c(idx_arr: np.ndarray, spatial: tuple[int, ...]) -> np.ndarray:
    """Convert Fortran-order flat indices (GUDHI) to C-order flat indices (PyTorch)."""
    idx_arr = np.asarray(idx_arr, dtype=np.int64)
    if idx_arr.size == 0:
        return idx_arr
    return np.ravel_multi_index(
        np.unravel_index(idx_arr, spatial, order="F"), spatial, order="C"
    ).astype(np.int64, copy=False)


def _gudhi_pair_indices_for_map(neg_prob: np.ndarray):
    spatial = neg_prob.shape
    cc = gudhi.CubicalComplex(top_dimensional_cells=np.ascontiguousarray(neg_prob, dtype=np.float64))
    cc.compute_persistence(homology_coeff_field=2, min_persistence=0.0)
    reg_list, ess_list = cc.cofaces_of_persistence_pairs()
    ndim = neg_prob.ndim
    by_dim: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(ndim):
        births, deaths = [], []
        if k < len(reg_list) and len(reg_list[k]) > 0:
            arr = np.asarray(reg_list[k], dtype=np.int64)
            births.append(_f_to_c(arr[:, 0], spatial))
            deaths.append(_f_to_c(arr[:, 1], spatial))
        if k == 0 and k < len(ess_list) and len(ess_list[k]) > 0:
            ess = _f_to_c(np.asarray(ess_list[k], dtype=np.int64), spatial)
            births.append(ess)
            deaths.append(np.full(len(ess), -1, dtype=np.int64))
        if births:
            by_dim.append((np.concatenate(births), np.concatenate(deaths)))
        else:
            by_dim.append((np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)))
    return by_dim


def _gudhi_mask_betti(mask_bool: np.ndarray) -> tuple[int, ...]:
    arr = np.where(mask_bool, 0.0, 1.0)
    cc = gudhi.CubicalComplex(top_dimensional_cells=arr)
    cc.compute_persistence(homology_coeff_field=2, min_persistence=0.0)
    bettis = []
    for k in range(mask_bool.ndim):
        iv = np.reshape(cc.persistence_intervals_in_dimension(k), (-1, 2))
        if len(iv) == 0:
            bettis.append(0)
        else:
            bettis.append(int(np.sum((iv[:, 0] < 0.5) & (iv[:, 1] > 0.5))))
    return tuple(bettis)


class GudhiTopologicalLoss(nn.Module):
    """Exact GUDHI T-construction counterpart to `cripser.torch.TopologicalLoss`."""

    def __init__(self, spatial_dims: int = 2, reduction: str = "mean"):
        super().__init__()
        self.spatial_dims = spatial_dims
        self.reduction = reduction

    def forward(
        self,
        probs: torch.Tensor,
        masks: torch.Tensor | None = None,
        executor: ThreadPoolExecutor | None = None,
        *,
        target_betti: torch.Tensor | None = None,
    ) -> torch.Tensor:
        spatial = probs.shape[-self.spatial_dims:]
        leading = probs.shape[:-self.spatial_dims]
        # Both implementations score the intervals in float64 on the CPU
        # and return the loss to the training device.
        cpu = probs.cpu()
        probs_2d = cpu.reshape(-1, int(np.prod(spatial)))
        if (masks is None) == (target_betti is None):
            raise ValueError("Give either masks or target_betti")
        probs_cpu = cpu.detach().numpy().reshape(-1, *spatial)
        apply = map if executor is None else executor.map
        all_pairs = list(apply(_gudhi_pair_indices_for_map, -probs_cpu))
        if target_betti is None:
            masks_cpu = masks.detach().cpu().numpy().reshape(-1, *spatial) > 0.5
            all_targets = list(apply(_gudhi_mask_betti, masks_cpu))
        else:
            if target_betti.shape != (*leading, self.spatial_dims):
                raise ValueError("Expected one Betti count per map and degree")
            all_targets = target_betti.reshape(-1, self.spatial_dims).tolist()

        device = cpu.device
        losses = []
        for i in range(probs_2d.shape[0]):
            p_flat = probs_2d[i]
            by_dim = all_pairs[i]
            val = p_flat.new_zeros(())
            for k, target_k in enumerate(all_targets[i]):
                b_idx, d_idx = by_dim[k]
                if len(b_idx) == 0:
                    val = val + float(target_k)
                    continue
                b_t = torch.as_tensor(b_idx, dtype=torch.long, device=device)
                b_vals = p_flat[b_t].double()
                has_d = d_idx >= 0
                if np.all(has_d):
                    d_t = torch.as_tensor(d_idx, dtype=torch.long, device=device)
                    lengths = b_vals - p_flat[d_t]
                else:
                    d_safe = np.where(has_d, d_idx, 0)
                    d_t = torch.as_tensor(d_safe, dtype=torch.long, device=device)
                    has_d_t = torch.as_tensor(has_d, dtype=torch.bool, device=device)
                    d_vals = torch.where(has_d_t, p_flat[d_t], p_flat.new_zeros(()))
                    lengths = b_vals - d_vals
                n = lengths.numel()
                if target_k > 0:
                    if target_k >= n:
                        val = val + (1.0 - lengths).square().sum() + float(target_k - n)
                    else:
                        targets = torch.zeros_like(lengths)
                        targets[lengths.detach().topk(target_k, sorted=False).indices] = 1
                        val = val + (lengths - targets).square().sum()
                else:
                    val = val + lengths.square().sum()
            losses.append(val)
        out = torch.stack(losses).reshape(leading)
        if self.reduction == "mean":
            out = out.mean()
        elif self.reduction == "sum":
            out = out.sum()
        return out.to(device=probs.device, dtype=torch.promote_types(probs.dtype, torch.float32))


def verify_gudhi_baseline(device: torch.device) -> dict:
    print("=== 1. Verifying GUDHI T-construction baseline vs cripser.torch ===")
    rng = np.random.default_rng(77)
    checks = {}

    try:
        cc_v = gudhi.CubicalComplex(vertices=rng.random((4, 4)))
        cc_v.compute_persistence()
        cc_v.cofaces_of_persistence_pairs()
        checks["gudhi_v_cofaces_raises"] = False
    except (RuntimeError, AssertionError):
        checks["gudhi_v_cofaces_raises"] = True

    for name, shape, sdims in [("2d_8x8", (1, 1, 8, 8), 2), ("3d_6x6x6", (1, 1, 6, 6, 6), 3)]:
        p_np = rng.uniform(0.05, 0.95, size=shape).astype(np.float64)
        mask_np = np.zeros(shape, dtype=np.float64)
        if sdims == 2:
            mask_np[0, 0, 1:7, 1:7] = 1.0
            mask_np[0, 0, 3:5, 3:5] = 0.0
        else:
            mask_np[0, 0, 1:5, 1:5, 1:5] = 1.0
            mask_np[0, 0, 2:4, 2:4, 2:4] = 0.0

        p1 = torch.tensor(p_np, device=device, dtype=torch.float64, requires_grad=True)
        p2 = torch.tensor(p_np, device=device, dtype=torch.float64, requires_grad=True)
        m = torch.tensor(mask_np, device=device, dtype=torch.float64)

        crit_c = TopologicalLoss(spatial_dims=sdims, filtration="T")
        crit_g = GudhiTopologicalLoss(spatial_dims=sdims)

        l1 = crit_c(p1, m)
        l2 = crit_g(p2, m)
        l1.backward()
        l2.backward()

        counts = cached_mask_betti(m, sdims)
        for inputs, criterion, online in ((p1, crit_c, l1), (p2, crit_g, l2)):
            cached = criterion(inputs, target_betti=counts)
            torch.testing.assert_close(cached, online)
            torch.testing.assert_close(torch.autograd.grad(cached, inputs)[0], inputs.grad)

        loss_diff = float(abs(l1.item() - l2.item()))
        grad_diff = float((p1.grad - p2.grad).abs().max().item())
        assert loss_diff < 1e-12, f"{name} loss diff {loss_diff}"
        assert grad_diff < 1e-12, f"{name} grad diff {grad_diff}"

        p_gc = torch.tensor(p_np, dtype=torch.float64, requires_grad=True)
        m_gc = torch.tensor(mask_np, dtype=torch.float64)
        gc_ok = bool(torch.autograd.gradcheck(lambda x: crit_c(x, m_gc), (p_gc,), eps=1e-6, atol=1e-5))
        assert gc_ok, f"{name} gradcheck failed"

        checks[name] = {"loss_diff": loss_diff, "max_grad_diff": grad_diff,
                        "gradcheck_ok": gc_ok, "cached_matches_online": True}
        print(f"  {name} (tie-free): loss_diff={loss_diff:.2e}, max_grad_diff={grad_diff:.2e}, gradcheck={gc_ok}")

    # Constant tied 3x3 check: identical forward loss, different tie-broken endpoint choice.
    p_tied_np = np.full((1, 1, 3, 3), 0.5, dtype=np.float64)
    m_tied = torch.ones((1, 1, 3, 3), dtype=torch.float64, device=device)
    pt1 = torch.tensor(p_tied_np, device=device, dtype=torch.float64, requires_grad=True)
    pt2 = torch.tensor(p_tied_np, device=device, dtype=torch.float64, requires_grad=True)
    lt1 = TopologicalLoss(spatial_dims=2, filtration="T")(pt1, m_tied)
    lt2 = GudhiTopologicalLoss(spatial_dims=2)(pt2, m_tied)
    lt1.backward()
    lt2.backward()
    checks["tied_3x3_constant"] = {
        "cripser_loss": float(lt1.item()),
        "gudhi_loss": float(lt2.item()),
        "loss_diff": float(abs(lt1.item() - lt2.item())),
        "max_grad_diff": float((pt1.grad - pt2.grad).abs().max().item()),
    }
    print(f"  tied_3x3_constant: loss_diff={checks['tied_3x3_constant']['loss_diff']:.2e}, "
          f"max_grad_diff={checks['tied_3x3_constant']['max_grad_diff']:.2f}")
    for shape in ((17, 19), (8, 9, 10)):
        dims = len(shape)
        cr = TopologicalLoss(spatial_dims=dims, filtration="T")
        gh = GudhiTopologicalLoss(spatial_dims=dims)
        for quantized in (False, True):
            diffs = []
            for _ in range(20):
                a = rng.random((1, 1, *shape))
                if quantized:
                    a = np.floor(a * 8) / 8
                p = torch.tensor(a, device=device, requires_grad=True)
                counts = torch.tensor([[[1] + [0] * (dims - 1)]])
                x, y = (fn(p, target_betti=counts) for fn in (cr, gh))
                dx, dy = (torch.autograd.grad(value, p)[0] for value in (x, y))
                torch.testing.assert_close(x, y, rtol=0, atol=1e-11)
                if not quantized:
                    torch.testing.assert_close(dx, dy, rtol=0, atol=1e-11)
                diffs.append([abs(x.item() - y.item()), (dx - dy).abs().max().item()])
            checks[f"{dims}d_{'quantized' if quantized else 'continuous'}"] = diffs
    return checks


class ConvBlock2D(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class SmallUNet2D(nn.Module):
    def __init__(self, base: int = 16):
        super().__init__()
        self.e1 = ConvBlock2D(1, base)
        self.e2 = ConvBlock2D(base, base * 2)
        self.b = ConvBlock2D(base * 2, base * 4)
        self.u2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.d2 = ConvBlock2D(base * 4, base * 2)
        self.u1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.d1 = ConvBlock2D(base * 2, base)
        self.head = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool2d(e1, 2))
        b = self.b(F.max_pool2d(e2, 2))
        d2 = self.d2(torch.cat([self.u2(b), e2], dim=1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], dim=1))
        return self.head(d1)


class ConvBlock3D(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(c_in, c_out, 3, padding=1),
            nn.BatchNorm3d(c_out),
            nn.GELU(),
            nn.Conv3d(c_out, c_out, 3, padding=1),
            nn.BatchNorm3d(c_out),
            nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class SmallUNet3D(nn.Module):
    def __init__(self, base: int = 12):
        super().__init__()
        self.e1 = ConvBlock3D(1, base)
        self.e2 = ConvBlock3D(base, base * 2)
        self.b = ConvBlock3D(base * 2, base * 4)
        self.u2 = nn.ConvTranspose3d(base * 4, base * 2, 2, stride=2)
        self.d2 = ConvBlock3D(base * 4, base * 2)
        self.u1 = nn.ConvTranspose3d(base * 2, base, 2, stride=2)
        self.d1 = ConvBlock3D(base * 2, base)
        self.head = nn.Conv3d(base, 1, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool3d(e1, 2))
        b = self.b(F.max_pool3d(e2, 2))
        d2 = self.d2(torch.cat([self.u2(b), e2], dim=1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], dim=1))
        return self.head(d1)


def bce_dice_loss(logits: torch.Tensor, masks: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, masks)
    probs = torch.sigmoid(logits)
    axes = tuple(range(2, logits.ndim))
    inter = (probs * masks).sum(dim=axes)
    denom = probs.sum(dim=axes) + masks.sum(dim=axes)
    dice = (2.0 * inter + eps) / (denom + eps)
    return bce + (1.0 - dice).mean()


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def benchmark_step_throughput(device: torch.device, *, quick: bool = False) -> list[dict]:
    print("\n=== 2. Controlled U-Net Training Step Latency ===")
    rows = []
    n_cpus = os.cpu_count() or 8
    configs = [
        ("2D_8x128", 2, (8, 1, 128, 128), min(8, n_cpus)),
        ("2D_8x256", 2, (8, 1, 256, 256), min(8, n_cpus)),
        ("3D_4x48", 3, (4, 1, 48, 48, 48), min(4, n_cpus)),
        ("3D_2x64", 3, (2, 1, 64, 64, 64), min(2, n_cpus)),
    ]

    if quick:
        configs = [("2D_2x32", 2, (2, 1, 32, 32), 2), ("3D_2x12", 3, (2, 1, 12, 12, 12), 2)]
    n_warm, n_runs = (1, 2) if quick else (2, 10)
    for label, sdims, shape, pool_workers in configs:
        torch.manual_seed(0)
        x = torch.randn(shape, device=device)
        masks = torch.zeros(shape, device=device)
        if sdims == 2:
            h = shape[-1]
            masks[:, :, h // 4: 3 * h // 4, h // 4: 3 * h // 4] = 1.0
            masks[:, :, 3 * h // 8: 5 * h // 8, 3 * h // 8: 5 * h // 8] = 0.0
            model_cls, base = SmallUNet2D, 16
        else:
            s = shape[-1]
            masks[:, :, s // 4: 3 * s // 4, s // 4: 3 * s // 4, s // 4: 3 * s // 4] = 1.0
            masks[:, :, 3 * s // 8: 5 * s // 8, 3 * s // 8: 5 * s // 8, 3 * s // 8: 5 * s // 8] = 0.0
            model_cls, base = SmallUNet3D, 12

        init_model = model_cls(base=base).to(device)
        init_state = {k: v.detach().cpu().clone() for k, v in init_model.state_dict().items()}
        del init_model

        pool = ThreadPoolExecutor(max_workers=pool_workers)
        native_threads = 1 if sdims == 2 else max(1, n_cpus // pool_workers)
        c_topo_seq = TopologicalLoss(spatial_dims=sdims, filtration="T")
        c_topo_pool = TopologicalLoss(spatial_dims=sdims, filtration="T", n_threads=native_threads)
        c_single = TopologicalLoss(spatial_dims=sdims, filtration="T", n_threads=1)
        c_land_pool = LandscapeLoss(spatial_dims=sdims, filtration="T", superlevel=True, value_range=(0.0, 1.0), n_threads=native_threads)
        c_wass_pool = WassersteinLoss(spatial_dims=sdims, filtration="T", superlevel=True, value_range=(0.0, 1.0), n_threads=native_threads)
        g_topo = GudhiTopologicalLoss(spatial_dims=sdims)
        counts = cached_mask_betti(masks, sdims)

        methods = [
            ("pixel_only", lambda p: 0.0),
            ("cripser_topo_seq", lambda p: c_topo_seq(p, masks)),
            ("cripser_topo_pool", lambda p: c_topo_pool(p, masks, executor=pool)),
            ("cripser_topo_pool_cached", lambda p: c_topo_pool(p, target_betti=counts, executor=pool)),
            ("cripser_topo_pool_one", lambda p: c_single(p, target_betti=counts, executor=pool)),
            ("cripser_land_pool", lambda p: c_land_pool(p, masks, executor=pool)),
        ]
        if sdims == 2:
            methods.append(("cripser_wass_pool", lambda p: c_wass_pool(p, masks, executor=pool)))
        methods.extend([
            ("gudhi_topo_seq", lambda p: g_topo(p, masks)),
            ("gudhi_topo_pool", lambda p: g_topo(p, masks, executor=pool)),
            ("gudhi_topo_pool_cached", lambda p: g_topo(p, target_betti=counts, executor=pool)),
        ])

        entry = {
            "config": label,
            "shape": list(shape),
            "pool_workers": pool_workers,
            "native_threads_per_worker": native_threads,
            "timings_ms": {},
            "samples_ms": {},
            "iqr_ms": {},
            "initial_loss": {},
            "protocol": {},
        }
        learners = []
        for mname, extra_fn in methods:
            # Keep independent Adam states for the timed updates.
            model = model_cls(base=base).to(device)
            model.load_state_dict({k: v.to(device) for k, v in init_state.items()})
            opt = torch.optim.Adam(model.parameters(), lr=1e-3)

            learners.append((mname, extra_fn, model, opt))
            entry["samples_ms"][mname] = []
        # Use the pixel-only trajectory as the source of common weights and
        # batch-normalization buffers. State copies fall outside the timer.
        entry["weight_source"] = "pixel_only"
        entry["topo_losses"] = {}
        for i in range(n_warm + n_runs):
            pixel_model = learners[0][2]
            for _, _, model, _ in learners[1:]:
                model.load_state_dict(pixel_model.state_dict())
            start = i % len(learners)
            for mname, extra_fn, model, opt in learners[start:] + learners[:start]:
                _sync(device)
                t0 = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                logits = model(x)
                loss = bce_dice_loss(logits, masks)
                if mname != "pixel_only":
                    loss = loss + 0.3 * extra_fn(logits.sigmoid())
                loss.backward()
                opt.step()
                _sync(device)
                dt = (time.perf_counter() - t0) * 1000.0
                if i == 0:
                    entry["initial_loss"][mname] = loss.item()
                if "_topo_" in mname:
                    entry["topo_losses"].setdefault(mname, []).append(loss.item())
                if i >= n_warm:
                    entry["samples_ms"][mname].append(dt)
        for mname, times in entry["samples_ms"].items():
            med = median(times)
            entry["timings_ms"][mname] = med
            q1, q3 = np.percentile(times, [25, 75])
            entry["iqr_ms"][mname] = float(q3 - q1)
            entry["protocol"][mname] = {"warmup": n_warm, "runs": n_runs}
            print(f"  {label:10s} {mname:20s}: {med:8.2f} ms/step (w={n_warm}, r={n_runs})")
        pool.shutdown()
        for losses in entry["topo_losses"].values():
            np.testing.assert_allclose(losses, entry["topo_losses"]["cripser_topo_pool"],
                                       rtol=1e-5, atol=1e-6)
        rows.append(entry)
    return rows


def make_2d_hard(n_samples: int, seed: int, size: int = 64):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    imgs = np.zeros((n_samples, 1, size, size), dtype=np.float32)
    masks = np.zeros((n_samples, 1, size, size), dtype=np.float32)
    for i in range(n_samples):
        n_obj = int(rng.integers(1, 4))
        placed: list[tuple[float, float, float]] = []
        clean = np.zeros((size, size), dtype=np.float32)
        noisy = np.zeros((size, size), dtype=np.float32)
        for _ in range(n_obj * 30):
            if len(placed) >= n_obj:
                break
            is_ring = bool(rng.random() < 0.78)
            r_out = float(rng.uniform(7.5, 11.5))
            cy = float(rng.uniform(r_out + 2, size - r_out - 2))
            cx = float(rng.uniform(r_out + 2, size - r_out - 2))
            if any(np.hypot(cy - py, cx - px) < r_out + pr + 2.5 for py, px, pr in placed):
                continue
            placed.append((cy, cx, r_out))
            dist = np.hypot(yy - cy, xx - cx)
            if is_ring:
                r_in = float(rng.uniform(3.5, r_out - 2.3))
                obj = (dist <= r_out) & (dist >= r_in)
                clean[obj] = 1.0
                obj_img = obj.astype(np.float32) * 0.78
                for _g in range(int(rng.integers(2, 4))):
                    ang = float(rng.uniform(0, 2 * np.pi))
                    ang_diff = np.abs(np.angle(np.exp(1j * (np.arctan2(yy - cy, xx - cx) - ang))))
                    half_w = float(rng.uniform(0.28, 0.45))
                    obj_img[obj & (ang_diff < half_w)] *= float(rng.uniform(0.0, 0.14))
                noisy = np.maximum(noisy, obj_img)
            else:
                obj = dist <= r_out * 0.62
                clean[obj] = 1.0
                noisy = np.maximum(noisy, obj.astype(np.float32) * 0.76)
        for _d in range(int(rng.integers(1, 3))):
            by = float(rng.uniform(6, size - 6))
            bx = float(rng.uniform(6, size - 6))
            bd = np.hypot(yy - by, xx - bx)
            blob = float(rng.uniform(0.32, 0.48)) * np.exp(-(bd ** 2) / (2.0 * 2.2 ** 2))
            noisy = np.maximum(noisy, blob.astype(np.float32))
        noise = rng.normal(0.0, 0.40, size=(size, size)).astype(np.float32)
        imgs[i, 0] = np.clip(noisy + noise, -1.0, 1.8)
        masks[i, 0] = clean
    return torch.from_numpy(imgs), torch.from_numpy(masks)


def make_3d_hard(n_samples: int, seed: int, size: int = 32):
    rng = np.random.default_rng(seed)
    zz, yy, xx = np.mgrid[0:size, 0:size, 0:size].astype(np.float32)
    imgs = np.zeros((n_samples, 1, size, size, size), dtype=np.float32)
    masks = np.zeros((n_samples, 1, size, size, size), dtype=np.float32)
    for i in range(n_samples):
        clean = np.zeros((size, size, size), dtype=np.float32)
        noisy = np.zeros((size, size, size), dtype=np.float32)
        kind = i % 3
        if kind == 0:
            cz, cy, cx = [float(rng.uniform(13.5, 18.5)) for _ in range(3)]
            r_out = float(rng.uniform(9.0, 11.2))
            r_in = float(rng.uniform(5.2, r_out - 2.2))
            d = np.sqrt((zz - cz) ** 2 + (yy - cy) ** 2 + (xx - cx) ** 2)
            shell = (d <= r_out) & (d >= r_in)
            clean[shell] = 1.0
            vol = shell.astype(np.float32) * 0.72
            for _ in range(3):
                vec = rng.normal(size=3)
                vec /= np.linalg.norm(vec) + 1e-6
                pc = np.array([cz, cy, cx]) + vec * ((r_out + r_in) * 0.5)
                pd = np.sqrt((zz - pc[0]) ** 2 + (yy - pc[1]) ** 2 + (xx - pc[2]) ** 2)
                vol[shell & (pd < float(rng.uniform(3.2, 4.4)))] *= float(rng.uniform(0.0, 0.12))
            noisy = vol
        elif kind == 1:
            cz, cy, cx = [float(rng.uniform(13.5, 18.5)) for _ in range(3)]
            R = float(rng.uniform(7.4, 9.2))
            r = float(rng.uniform(2.1, 2.7))
            rad_xy = np.hypot(yy - cy, xx - cx)
            torus = (rad_xy - R) ** 2 + (zz - cz) ** 2 <= r ** 2
            clean[torus] = 1.0
            vol = torus.astype(np.float32) * 0.72
            for _ in range(3):
                ang = float(rng.uniform(0, 2 * np.pi))
                pz, py, px = cz, cy + R * np.sin(ang), cx + R * np.cos(ang)
                pd = np.sqrt((zz - pz) ** 2 + (yy - py) ** 2 + (xx - px) ** 2)
                vol[torus & (pd < float(rng.uniform(2.8, 3.8)))] *= float(rng.uniform(0.0, 0.12))
            noisy = vol
        else:
            # Leave a gap along z so the ball cannot touch the torus, even
            # at a corner under the T-construction.
            cz, cy, cx = rng.uniform(12.0, 15.5, size=3)
            R, r = rng.uniform(6.0, 7.8), rng.uniform(2.1, 2.6)
            rad_xy = np.hypot(yy - cy, xx - cx)
            torus = (rad_xy - R) ** 2 + (zz - cz) ** 2 <= r ** 2
            sz = rng.uniform(24.0, 26.0)
            sy, sx = rng.uniform(5.0, 26.0, size=2)
            sd = np.sqrt((zz - sz) ** 2 + (yy - sy) ** 2 + (xx - sx) ** 2)
            sphere = sd <= rng.uniform(2.8, 3.6)
            clean[torus | sphere] = 1.0
            vol = (torus | sphere).astype(np.float32) * 0.72
            for _ in range(2):
                ang = float(rng.uniform(0, 2 * np.pi))
                pz, py, px = cz, cy + R * np.sin(ang), cx + R * np.cos(ang)
                pd = np.sqrt((zz - pz) ** 2 + (yy - py) ** 2 + (xx - px) ** 2)
                vol[torus & (pd < float(rng.uniform(2.6, 3.5)))] *= float(rng.uniform(0.0, 0.12))
            noisy = vol
        bz, by, bx = [float(rng.uniform(5, size - 5)) for _ in range(3)]
        bd = np.sqrt((zz - bz) ** 2 + (yy - by) ** 2 + (xx - bx) ** 2)
        noisy = np.maximum(noisy, (0.38 * np.exp(-(bd ** 2) / 5.0)).astype(np.float32))
        noise = rng.normal(0.0, 0.56, size=(size, size, size)).astype(np.float32)
        # Orient the torus axis along any of the three coordinate axes.
        axes = rng.permutation(3)
        imgs[i, 0] = np.clip(noisy + noise, -1.0, 2.0).transpose(axes)
        masks[i, 0] = clean.transpose(axes)
    return torch.from_numpy(imgs), torch.from_numpy(masks)


@torch.no_grad()
def eval_segmentation(model, x_te, y_te, device: torch.device, sdims: int, batch_size: int = 32) -> dict:
    model.eval()
    preds = []
    for i in range(0, len(x_te), batch_size):
        logits = model(x_te[i:i + batch_size].to(device))
        preds.append((logits.sigmoid() > 0.5).float().cpu())
    pred_bin = torch.cat(preds, dim=0)
    axes = tuple(range(2, pred_bin.ndim))
    inter = (pred_bin * y_te).sum(dim=axes)
    denom = pred_bin.sum(dim=axes) + y_te.sum(dim=axes)
    dice = ((2.0 * inter + 1e-6) / (denom + 1e-6)).mean(dim=1)
    b_true = betti_numbers(y_te.squeeze(1), filtration="T", spatial_dims=sdims)
    b_pred = betti_numbers(pred_bin.squeeze(1), filtration="T", spatial_dims=sdims)
    diff = (b_pred - b_true).abs()
    l1_err = diff.sum(dim=-1).float()
    exact_match = (l1_err == 0).float()
    metrics = {
        "dice": dice.mean().item(),
        "exact_betti_match": exact_match.mean().item(),
        "betti_l1_error": l1_err.mean().item(),
        "betti_mae_by_degree": diff.float().mean(0).tolist(),
        "empty_predictions": int((b_pred[:, 0] == 0).sum()),
    }
    # Group by true topology, including any additional components.
    metrics["by_target_betti"] = []
    for target in torch.unique(b_true, dim=0):
        subset = (b_true == target).all(-1)
        metrics["by_target_betti"].append({
            "target": target.tolist(), "n": int(subset.sum()),
            "dice": dice[subset].mean().item(),
            "exact_betti_match": exact_match[subset].mean().item(),
            "betti_l1_error": l1_err[subset].mean().item(),
        })
    return metrics


def _check_split(train: torch.Tensor, test: torch.Tensor, sdims: int) -> dict:
    """Reject reused targets and verify the intended digital topology."""
    seen = set()
    summary = {}
    for name, masks in (("train", train), ("test", test)):
        packed = np.packbits(masks.numpy().astype(bool).reshape(len(masks), -1), axis=1)
        for i, row in enumerate(packed):
            key = row.tobytes()
            if key in seen:
                raise ValueError(f"Repeated {sdims}D target in {name} at index {i}")
            seen.add(key)
        counts = cached_mask_betti(masks, sdims).reshape(-1, sdims)
        if sdims == 3:
            if any(masks.select(axis, side).any() for axis in range(2, 5) for side in (0, -1)):
                raise ValueError(f"3D target touches the boundary in {name}")
            expected = torch.tensor([[1, 0, 1], [1, 1, 0], [2, 1, 0]])
            torch.testing.assert_close(counts, expected[torch.arange(len(masks)) % 3])
        else:
            components, holes = counts.unbind(1)
            if not ((1 <= components) & (components <= 3) & (holes <= components)).all():
                raise ValueError(f"Unexpected 2D topology in {name}")
        summary[name] = {"unique_masks": len(masks), "sha256": hashlib.sha256(packed).hexdigest()}
    return summary


def _summarize(results: dict) -> None:
    baseline = results["per_seed"]["bce_dice"]
    for method, runs in results["per_seed"].items():
        summary = {}
        paired = {}
        for metric in ("dice", "exact_betti_match", "betti_l1_error", "finetune_s"):
            values = [r[metric] for r in runs]
            summary[metric] = {"mean": mean(values), "std": stdev(values) if len(values) > 1 else None}
            if method != "bce_dice":
                diffs = [r[metric] - b[metric] for r, b in zip(runs, baseline)]
                paired[metric] = {
                    "differences": diffs, "mean": mean(diffs),
                    "std": stdev(diffs) if len(diffs) > 1 else None,
                }
        results["summary"][method] = summary
        if paired:
            results["paired_vs_bce_dice"][method] = paired


def _run_segmentation(device: torch.device, seeds: list[int], sdims: int, quick: bool) -> dict:
    print(f"\n=== Controlled {sdims}D segmentation ===")
    if sdims == 2:
        generate, offset, model_cls = make_2d_hard, 5000, SmallUNet2D
        ntrain, ntest, bs, warmup, epochs = 96, 300, 16, 35, 30
        workers = min(8, os.cpu_count() or 4)
        native_threads = 1
    else:
        generate, offset, model_cls = make_3d_hard, 7000, SmallUNet3D
        ntrain, ntest, bs, warmup, epochs = 48, 120, 8, 30, 25
        workers = min(4, os.cpu_count() or 4)
        native_threads = max(1, (os.cpu_count() or 4) // workers)
    if quick:
        ntrain, ntest, bs, warmup, epochs = 6, 6, 3, 1, 1
        workers, native_threads = 2, 1
    methods = ["bce_dice", "cripser_topo", "cripser_landscape"]
    if sdims == 2:
        methods.append("cripser_wasserstein")
    results = {
        "per_seed": {m: [] for m in methods}, "summary": {}, "paired_vs_bce_dice": {},
        "gudhi_seed0_time_s": None, "gudhi_seed0_metrics": None, "splits": [],
        "protocol": {"batch_size": bs, "warmup_epochs": warmup, "finetune_epochs": epochs,
                     "cudnn_deterministic": torch.backends.cudnn.deterministic,
                     "pool_workers": workers, "native_threads_per_worker": native_threads},
    }
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        x_tr, y_tr = generate(ntrain, seed=offset + seed)
        x_te, y_te = generate(ntest, seed=offset + 1000 + seed)
        results["splits"].append({"seed": seed, **_check_split(y_tr, y_te, sdims)})
        base_model = model_cls().to(device)
        opt = torch.optim.Adam(base_model.parameters(), lr=2e-3)
        base_model.train()
        for _ep in range(warmup):
            perm = torch.randperm(len(x_tr))
            for i in range(0, len(x_tr), bs):
                idx = perm[i:i + bs]
                xb, yb = x_tr[idx].to(device), y_tr[idx].to(device)
                opt.zero_grad(set_to_none=True)
                loss = bce_dice_loss(base_model(xb), yb)
                loss.backward()
                opt.step()
        init_state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
        perm_gen = torch.Generator().manual_seed(10_000 * (sdims - 1) + seed)
        epoch_perms = [torch.randperm(len(x_tr), generator=perm_gen) for _ in range(epochs)]
        # Cached runs share the training targets and minibatches with the
        # online comparison, including the pixel loss.
        run_list = list(methods)
        if seed == 0:
            run_list.extend(["gudhi_topo", "cripser_topo_cached", "gudhi_topo_cached"])
            counts = cached_mask_betti(y_tr, sdims)
        options = dict(spatial_dims=sdims, filtration="T", n_threads=native_threads)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for m in run_list:
                model = model_cls().to(device)
                model.load_state_dict(init_state)
                opt_ft = torch.optim.Adam(model.parameters(), lr=1e-3)
                if m.startswith("cripser_topo"):
                    crit, weight = TopologicalLoss(**options), 0.3
                elif m == "cripser_landscape":
                    crit, weight = LandscapeLoss(superlevel=True, **options), 0.3
                elif m == "cripser_wasserstein":
                    crit, weight = WassersteinLoss(superlevel=True, **options), 0.6
                elif m.startswith("gudhi_topo"):
                    crit, weight = GudhiTopologicalLoss(spatial_dims=sdims), 0.3
                else:
                    crit, weight = None, 0.0
                model.train()
                train_losses, grad_norms = [], []
                _sync(device)
                t0 = time.perf_counter()
                for perm in epoch_perms:
                    for i in range(0, len(x_tr), bs):
                        idx = perm[i:i + bs]
                        xb, yb = x_tr[idx].to(device), y_tr[idx].to(device)
                        opt_ft.zero_grad(set_to_none=True)
                        logits = model(xb)
                        loss = bce_dice_loss(logits, yb)
                        if crit is not None:
                            if m.endswith("_cached"):
                                term = crit(logits.sigmoid(), target_betti=counts[idx], executor=pool)
                            else:
                                term = crit(logits.sigmoid(), yb, executor=pool)
                            loss = loss + weight * term
                        train_losses.append(loss.detach())
                        loss.backward()
                        grad_norms.append(torch.stack([p.grad.norm() for p in model.parameters()
                                                       if p.grad is not None]).norm())
                        opt_ft.step()
                _sync(device)
                elapsed = time.perf_counter() - t0
                losses = torch.stack(train_losses).cpu()
                ev = eval_segmentation(model, x_te, y_te, device, sdims, batch_size=32 if sdims == 2 else 16)
                rec = {"seed": seed, **ev, "finetune_s": elapsed, "initial_loss": losses[0].item(),
                       "epoch_mean_loss": losses.reshape(epochs, -1).mean(1).tolist(),
                       "epoch_mean_grad_norm": torch.stack(grad_norms).reshape(epochs, -1).mean(1).tolist()}
                if m == "gudhi_topo":
                    results["gudhi_seed0_time_s"] = elapsed
                    results["gudhi_seed0_metrics"] = rec
                elif m.endswith("_cached"):
                    results[f"{m}_seed0_metrics"] = rec
                else:
                    results["per_seed"][m].append(rec)
                print(f"  [{sdims}D s={seed}] {m:20s}: Dice={rec['dice']:.4f}  "
                      f"Betti={rec['exact_betti_match']*100:5.1f}%  L1={rec['betti_l1_error']:.3f}  "
                      f"t={elapsed:.2f}s")
    _summarize(results)
    return results


def run_2d(device: torch.device, seeds: list[int], *, quick: bool = False) -> dict:
    return _run_segmentation(device, seeds, 2, quick)


def run_3d(device: torch.device, seeds: list[int], *, quick: bool = False) -> dict:
    return _run_segmentation(device, seeds, 3, quick)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run controlled PyTorch benchmarks.")
    parser.add_argument("--out", type=Path, default=Path("benchmark_results/ml_benchmarks.json"))
    parser.add_argument("--seeds", type=int, nargs="+", help="Default 0 through 4, or just 0 in quick mode")
    parser.add_argument("--section", choices=("all", "verify", "step", "segmentation"), default="all")
    parser.add_argument("--quick", action="store_true", help="Small smoke run, unsuitable for timing")
    args = parser.parse_args()
    seeds = args.seeds or ([0] if args.quick else list(range(5)))
    if len(set(seeds)) != len(seeds):
        parser.error("Use distinct seeds")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = {
        "system": {**benchmark_provenance(), "device": device.type},
        "seeds": seeds, "quick": args.quick, "section": args.section,
    }
    if args.section in ("all", "verify"):
        payload["verification"] = verify_gudhi_baseline(device)
    if args.section in ("all", "step"):
        with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True):
            payload["step_throughput"] = benchmark_step_throughput(device, quick=args.quick)
    if args.section in ("all", "segmentation"):
        # Reuse deterministic convolution algorithms across the paired trajectories.
        with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True):
            payload["segmentation_2d"] = run_2d(device, seeds, quick=args.quick)
            payload["segmentation_3d"] = run_3d(device, seeds, quick=args.quick)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\nSaved results to {args.out}")


if __name__ == "__main__":
    main()
