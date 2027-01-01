# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""Controlled PyTorch differentiable topology benchmarks for CubicalRipser.

Measures:
  1. Exactness verification of a GUDHI T-construction autograd baseline
     against `cripser.torch.TopologicalLoss(..., filtration="T")` on generic
     (tie-free) 2D/3D tensors (forward loss, gradients, and `gradcheck`), plus
     a tied constant 3x3 check documenting identical loss with distinct
     tie-broken endpoint subgradients.
  2. Controlled GPU U-Net training step latency (2D and 3D): every method
     reloads the exact same initial model state and uses a fresh Adam
     optimizer on identical inputs and masks.
  3. Controlled 5-seed 2D (64^2) and 3D (32^3) variable-topology segmentation
     fine-tuning using identical precomputed minibatch permutations per seed.

Usage:
  python -X utf8 demo/benchmarks/run_ml_benchmarks.py --out results/ml.json
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime
import json
import os
import platform
from statistics import mean, median, stdev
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
        masks: torch.Tensor,
        executor: ThreadPoolExecutor | None = None,
    ) -> torch.Tensor:
        spatial = probs.shape[-self.spatial_dims:]
        leading = probs.shape[:-self.spatial_dims]
        probs_2d = probs.reshape(-1, int(np.prod(spatial)))
        masks_cpu = masks.detach().cpu().numpy().reshape(-1, *spatial) > 0.5
        probs_cpu = probs.detach().cpu().numpy().reshape(-1, *spatial)
        if executor is not None:
            futs = [executor.submit(_gudhi_pair_indices_for_map, -probs_cpu[i]) for i in range(probs_cpu.shape[0])]
            all_pairs = [f.result() for f in futs]
            betti_futs = [executor.submit(_gudhi_mask_betti, masks_cpu[i]) for i in range(masks_cpu.shape[0])]
            all_targets = [f.result() for f in betti_futs]
        else:
            all_pairs = [_gudhi_pair_indices_for_map(-probs_cpu[i]) for i in range(probs_cpu.shape[0])]
            all_targets = [_gudhi_mask_betti(masks_cpu[i]) for i in range(masks_cpu.shape[0])]

        device = probs.device
        losses = []
        for i in range(probs_2d.shape[0]):
            p_flat = probs_2d[i]
            by_dim = all_pairs[i]
            target_betti = all_targets[i]
            val = p_flat.new_zeros(())
            for k, target_k in enumerate(target_betti):
                b_idx, d_idx = by_dim[k]
                if len(b_idx) == 0:
                    val = val + float(target_k)
                    continue
                b_t = torch.as_tensor(b_idx, dtype=torch.long, device=device)
                b_vals = p_flat[b_t]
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
                        sl, _ = torch.sort(lengths, descending=True)
                        val = val + (1.0 - sl[:target_k]).square().sum() + sl[target_k:].square().sum()
                else:
                    val = val + lengths.square().sum()
            losses.append(val)
        out = torch.stack(losses).reshape(leading)
        if self.reduction == "mean":
            return out.mean()
        if self.reduction == "sum":
            return out.sum()
        return out


def verify_gudhi_baseline(device: torch.device) -> dict:
    print("=== 1. Verifying GUDHI T-construction baseline vs cripser.torch ===")
    rng = np.random.default_rng(77)
    checks = {}

    try:
        cc_v = gudhi.CubicalComplex(vertices=rng.random((4, 4)))
        cc_v.compute_persistence()
        cc_v.cofaces_of_persistence_pairs()
        checks["gudhi_v_cofaces_raises"] = False
    except RuntimeError:
        checks["gudhi_v_cofaces_raises"] = True
        print("  Confirmed: GUDHI cofaces_of_persistence_pairs() raises RuntimeError on V-construction.")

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

        loss_diff = float(abs(l1.item() - l2.item()))
        grad_diff = float((p1.grad - p2.grad).abs().max().item())
        assert loss_diff < 1e-12, f"{name} loss diff {loss_diff}"
        assert grad_diff < 1e-12, f"{name} grad diff {grad_diff}"

        p_gc = torch.tensor(p_np, dtype=torch.float64, requires_grad=True)
        m_gc = torch.tensor(mask_np, dtype=torch.float64)
        gc_ok = bool(torch.autograd.gradcheck(lambda x: crit_c(x, m_gc), (p_gc,), eps=1e-6, atol=1e-5))
        assert gc_ok, f"{name} gradcheck failed"

        checks[name] = {"loss_diff": loss_diff, "max_grad_diff": grad_diff, "gradcheck_ok": gc_ok}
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


def benchmark_step_throughput(device: torch.device) -> list[dict]:
    print("\n=== 2. Controlled GPU U-Net Training Step Latency ===")
    rows = []
    n_cpus = os.cpu_count() or 8
    configs = [
        ("2D_8x128", 2, (8, 1, 128, 128), min(8, n_cpus)),
        ("2D_8x256", 2, (8, 1, 256, 256), min(8, n_cpus)),
        ("3D_4x48", 3, (4, 1, 48, 48, 48), min(4, n_cpus)),
        ("3D_2x64", 3, (2, 1, 64, 64, 64), min(2, n_cpus)),
    ]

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
        c_land_pool = LandscapeLoss(spatial_dims=sdims, filtration="T", superlevel=True, value_range=(0.0, 1.0), n_threads=native_threads)
        c_wass_pool = WassersteinLoss(spatial_dims=sdims, filtration="T", superlevel=True, value_range=(0.0, 1.0), n_threads=native_threads)
        g_topo = GudhiTopologicalLoss(spatial_dims=sdims)

        methods = [
            ("pixel_only", lambda p: 0.0),
            ("cripser_topo_seq", lambda p: c_topo_seq(p, masks)),
            ("cripser_topo_pool", lambda p: c_topo_pool(p, masks, executor=pool)),
            ("cripser_land_pool", lambda p: c_land_pool(p, masks, executor=pool)),
        ]
        if sdims == 2:
            methods.append(("cripser_wass_pool", lambda p: c_wass_pool(p, masks, executor=pool)))
        methods.extend([
            ("gudhi_topo_seq", lambda p: g_topo(p, masks)),
            ("gudhi_topo_pool", lambda p: g_topo(p, masks, executor=pool)),
        ])

        entry = {
            "config": label,
            "shape": list(shape),
            "pool_workers": pool_workers,
            "native_threads_per_worker": native_threads,
            "timings_ms": {},
            "protocol": {},
        }
        for mname, extra_fn in methods:
            # Reset model weights and optimizer state so every method follows an identical trajectory.
            model = model_cls(base=base).to(device)
            model.load_state_dict({k: v.to(device) for k, v in init_state.items()})
            opt = torch.optim.Adam(model.parameters(), lr=1e-3)

            n_warm, n_runs = 2, 10
            if mname == "gudhi_topo_seq" and label in {"3D_4x48", "3D_2x64"}:
                n_warm, n_runs = 1, 5
            elif mname == "gudhi_topo_pool" and label == "3D_2x64":
                n_warm, n_runs = 1, 5

            times = []
            for i in range(n_warm + n_runs):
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
                if i >= n_warm:
                    times.append(dt)
            med = median(times)
            entry["timings_ms"][mname] = round(med, 2)
            entry["protocol"][mname] = {"warmup": n_warm, "runs": n_runs}
            print(f"  {label:10s} {mname:20s}: {med:8.2f} ms/step (w={n_warm}, r={n_runs})")
        pool.shutdown()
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
            cz, cy, cx = 15.0, 14.0, 14.0
            R, r = 6.8, 2.1
            rad_xy = np.hypot(yy - cy, xx - cx)
            torus = (rad_xy - R) ** 2 + (zz - cz) ** 2 <= r ** 2
            sd = np.sqrt((zz - 25.0) ** 2 + (yy - 24.0) ** 2 + (xx - 24.0) ** 2)
            sphere = sd <= 3.1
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
        imgs[i, 0] = np.clip(noisy + noise, -1.0, 2.0)
        masks[i, 0] = clean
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
    dice = ((2.0 * inter + 1e-6) / (denom + 1e-6)).mean().item()
    b_true = betti_numbers(y_te.squeeze(1), filtration="T", spatial_dims=sdims)
    b_pred = betti_numbers(pred_bin.squeeze(1), filtration="T", spatial_dims=sdims)
    diff = (b_pred - b_true).abs()
    exact_match = (diff.sum(dim=-1) == 0).float().mean().item()
    l1_err = diff.sum(dim=-1).float().mean().item()
    return {
        "dice": round(float(dice), 4),
        "exact_betti_match": round(float(exact_match), 4),
        "betti_l1_error": round(float(l1_err), 4),
    }


def run_2d(device: torch.device, seeds: list[int]) -> dict:
    print("\n=== 3. Controlled 2D Segmentation (64x64) ===")
    results = {"per_seed": {}, "summary": {}, "gudhi_seed0_time_s": None, "gudhi_seed0_metrics": None}
    methods = ["bce_dice", "cripser_topo", "cripser_landscape", "cripser_wasserstein"]
    for m in methods:
        results["per_seed"][m] = []

    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        x_tr, y_tr = make_2d_hard(96, seed=5000 + seed, size=64)
        x_te, y_te = make_2d_hard(300, seed=6000 + seed, size=64)

        base_model = SmallUNet2D(base=16).to(device)
        opt = torch.optim.Adam(base_model.parameters(), lr=2e-3)
        bs = 16
        base_model.train()
        for _ep in range(35):
            perm = torch.randperm(len(x_tr))
            for i in range(0, len(x_tr), bs):
                idx = perm[i:i + bs]
                xb, yb = x_tr[idx].to(device), y_tr[idx].to(device)
                opt.zero_grad(set_to_none=True)
                loss = bce_dice_loss(base_model(xb), yb)
                loss.backward()
                opt.step()
        init_state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}

        # Precompute identical minibatch permutations for every fine-tuning loss.
        perm_gen = torch.Generator().manual_seed(10_000 + seed)
        epoch_perms = [torch.randperm(len(x_tr), generator=perm_gen) for _ in range(30)]

        run_list = list(methods) + (["gudhi_topo"] if seed == 0 else [])
        pool = ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4))
        for m in run_list:
            model = SmallUNet2D(base=16).to(device)
            model.load_state_dict({k: v.to(device) for k, v in init_state.items()})
            opt_ft = torch.optim.Adam(model.parameters(), lr=1e-3)
            if m == "cripser_topo":
                crit, weight = TopologicalLoss(spatial_dims=2, filtration="T", n_threads=1), 0.3
            elif m == "cripser_landscape":
                crit, weight = LandscapeLoss(spatial_dims=2, filtration="T", superlevel=True, value_range=(0.0, 1.0), n_threads=1), 0.3
            elif m == "cripser_wasserstein":
                crit, weight = WassersteinLoss(spatial_dims=2, filtration="T", superlevel=True, value_range=(0.0, 1.0), n_threads=1), 0.6
            elif m == "gudhi_topo":
                crit, weight = GudhiTopologicalLoss(spatial_dims=2), 0.3
            else:
                crit, weight = None, 0.0

            model.train()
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
                        loss = loss + weight * crit(logits.sigmoid(), yb, executor=pool)
                    loss.backward()
                    opt_ft.step()
            _sync(device)
            elapsed = time.perf_counter() - t0
            ev = eval_segmentation(model, x_te, y_te, device, sdims=2)
            rec = {"seed": seed, **ev, "finetune_s": round(elapsed, 2)}
            if m == "gudhi_topo":
                results["gudhi_seed0_time_s"] = rec["finetune_s"]
                results["gudhi_seed0_metrics"] = rec
            else:
                results["per_seed"][m].append(rec)
            print(f"  [2D s={seed}] {m:20s}: Dice={rec['dice']:.4f}  Betti={rec['exact_betti_match']*100:5.1f}%  L1={rec['betti_l1_error']:.3f}  t={rec['finetune_s']:.2f}s")
        pool.shutdown()

    if len(seeds) >= 2:
        for m in methods:
            recs = results["per_seed"][m]
            results["summary"][m] = {
                k: {"mean": round(mean(r[k] for r in recs), 4), "std": round(stdev(r[k] for r in recs), 4)}
                for k in ["dice", "exact_betti_match", "betti_l1_error", "finetune_s"]
            }
    return results


def run_3d(device: torch.device, seeds: list[int]) -> dict:
    print("\n=== 4. Controlled 3D Segmentation (32^3) ===")
    results = {"per_seed": {}, "summary": {}, "gudhi_seed0_time_s": None, "gudhi_seed0_metrics": None}
    methods = ["bce_dice", "cripser_topo", "cripser_landscape"]
    for m in methods:
        results["per_seed"][m] = []

    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        x_tr, y_tr = make_3d_hard(48, seed=7000 + seed, size=32)
        x_te, y_te = make_3d_hard(120, seed=8000 + seed, size=32)

        base_model = SmallUNet3D(base=12).to(device)
        opt = torch.optim.Adam(base_model.parameters(), lr=2e-3)
        bs = 8
        base_model.train()
        for _ep in range(30):
            perm = torch.randperm(len(x_tr))
            for i in range(0, len(x_tr), bs):
                idx = perm[i:i + bs]
                xb, yb = x_tr[idx].to(device), y_tr[idx].to(device)
                opt.zero_grad(set_to_none=True)
                loss = bce_dice_loss(base_model(xb), yb)
                loss.backward()
                opt.step()
        init_state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}

        perm_gen = torch.Generator().manual_seed(20_000 + seed)
        epoch_perms = [torch.randperm(len(x_tr), generator=perm_gen) for _ in range(25)]

        run_list = list(methods) + (["gudhi_topo"] if seed == 0 else [])
        pool_workers = min(4, os.cpu_count() or 4)
        native_threads = max(1, (os.cpu_count() or 4) // pool_workers)
        pool = ThreadPoolExecutor(max_workers=pool_workers)
        for m in run_list:
            model = SmallUNet3D(base=12).to(device)
            model.load_state_dict({k: v.to(device) for k, v in init_state.items()})
            opt_ft = torch.optim.Adam(model.parameters(), lr=1e-3)
            if m == "cripser_topo":
                crit, weight = TopologicalLoss(spatial_dims=3, filtration="T", n_threads=native_threads), 0.3
            elif m == "cripser_landscape":
                crit, weight = LandscapeLoss(spatial_dims=3, filtration="T", superlevel=True, value_range=(0.0, 1.0), n_threads=native_threads), 0.3
            elif m == "gudhi_topo":
                crit, weight = GudhiTopologicalLoss(spatial_dims=3), 0.3
            else:
                crit, weight = None, 0.0

            model.train()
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
                        loss = loss + weight * crit(logits.sigmoid(), yb, executor=pool)
                    loss.backward()
                    opt_ft.step()
            _sync(device)
            elapsed = time.perf_counter() - t0
            ev = eval_segmentation(model, x_te, y_te, device, sdims=3, batch_size=16)
            rec = {"seed": seed, **ev, "finetune_s": round(elapsed, 2)}
            if m == "gudhi_topo":
                results["gudhi_seed0_time_s"] = rec["finetune_s"]
                results["gudhi_seed0_metrics"] = rec
            else:
                results["per_seed"][m].append(rec)
            print(f"  [3D s={seed}] {m:20s}: Dice={rec['dice']:.4f}  Betti={rec['exact_betti_match']*100:5.1f}%  L1={rec['betti_l1_error']:.3f}  t={rec['finetune_s']:.2f}s")
        pool.shutdown()

    if len(seeds) >= 2:
        for m in methods:
            recs = results["per_seed"][m]
            results["summary"][m] = {
                k: {"mean": round(mean(r[k] for r in recs), 4), "std": round(stdev(r[k] for r in recs), 4)}
                for k in ["dice", "exact_betti_match", "betti_l1_error", "finetune_s"]
            }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run controlled PyTorch benchmarks.")
    parser.add_argument("--out", type=Path, default=Path("benchmark_results/ml_benchmarks.json"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sys_info = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "platform": platform.platform(),
        "logical_cpus": os.cpu_count(),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cripser": cripser.__version__,
        "gudhi": gudhi.__version__,
    }
    print("System:", sys_info)

    payload = {
        "system": sys_info,
        "seeds": args.seeds,
        "verification": verify_gudhi_baseline(device),
        "step_throughput": benchmark_step_throughput(device),
        "segmentation_2d": run_2d(device, args.seeds),
        "segmentation_3d": run_3d(device, args.seeds),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved results to {args.out}")


if __name__ == "__main__":
    main()
