# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""Differentiable Wasserstein distance utilities based on POT."""

from __future__ import annotations

import math
import warnings
from typing import Sequence, Union

import numpy as np
import torch

from ._distance_assignment import transport_plan, wide_matching
from .utils import _INF_CUTOFF


TensorLike2D = Union[torch.Tensor, Sequence[float], Sequence[Sequence[float]]]


def _as_2d_tensor(data: TensorLike2D, *, name: str) -> torch.Tensor:
    if isinstance(data, torch.Tensor):
        points = data
    else:
        if isinstance(data, Sequence) and len(data):
            # NumPy preserves Python floats as doubles and honors typed NumPy scalars.
            try:
                data = np.asarray(data)
            except (TypeError, RuntimeError):
                # Sequences of bfloat16 or gradient-tracking scalar tensors need PyTorch.
                pass
        points = torch.as_tensor(data)
    if points.ndim == 1:
        points = points.unsqueeze(-1)
    if points.ndim != 2:
        raise ValueError(f"`{name}` must have shape (n, d) or (n,), got {tuple(points.shape)}.")
    if not points.is_floating_point():
        points = points.to(dtype=torch.float64)
    return points


def _extract_ot_points(
    data: TensorLike2D,
    *,
    name: str,
    dim: int | None,
) -> torch.Tensor:
    points = _as_2d_tensor(data, name=name)
    n = points.shape[0]

    # CubicalRipser output format: [dim, birth, death, ...]
    if points.shape[1] in {9, 11}:
        keep = torch.ones(n, dtype=torch.bool, device=points.device)
        if dim is not None:
            keep = keep & (points[:, 0].to(torch.int64) == int(dim))
        pairs = points[:, 1:3]
        # The core writes infinite values as DBL_MAX and -DBL_MAX.
        infinite = _INF_CUTOFF if pairs.dtype == torch.float64 else math.inf
        finite = (pairs.detach().abs() < infinite).all(dim=1)
        keep = keep & finite
        return pairs[keep]

    # GUDHI-style diagram: (birth, death)
    if points.shape[1] == 2:
        if points.shape[0] == 0:
            return points
        if points.device.type == "cpu":
            low, high = torch.aminmax(points.detach())
            if math.isfinite(low.item()) and math.isfinite(high.item()):
                return points
        keep = torch.isfinite(points).all(dim=1)
        return points[keep]

    if dim is not None:
        raise ValueError(
            "`dim` is only supported when inputs are CubicalRipser outputs "
            "with shape (n, 9)/(n, 11)."
        )
    if torch.any(~torch.isfinite(points)).item():
        raise ValueError(f"`{name}` contains non-finite coordinates.")
    return points


def _distance_to_diagonal(points: torch.Tensor, *, q: float) -> torch.Tensor:
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("Diagonal projection requires point arrays of shape (n, 2).")
    birth, death = points.unbind(dim=1)
    gap = (death - birth).abs()
    if q == 1.0:
        return gap
    # The two displacements to the midpoint each have magnitude |d - b| / 2.
    # Subtract first for close endpoints. Halving first handles opposite-sign
    # finite endpoints whose difference overflows.
    half_gap = (death * 0.5 - birth * 0.5).abs()
    if q < 1.0:
        # Preserve the midpoint projection for the supported quasi-norms.
        return torch.linalg.vector_norm(torch.stack((half_gap, half_gap), dim=1), ord=q, dim=1)
    scale = 2.0 ** (1.0 / q - 1.0)
    return torch.where(gap.isinf(), half_gap * (2.0 * scale), gap * scale)


def _cost_power(cost: torch.Tensor, exponent: float) -> torch.Tensor:
    if exponent == 1.0:
        return cost
    if exponent < 1.0:
        # Choose a zero gradient at exact matches where the power is singular.
        zero = cost == 0
        return cost.masked_fill(zero, 1.0).pow(exponent).masked_fill(zero, 0.0)
    return cost.pow(exponent)


class _AttachSelectedGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, detached_used, replayed_ground, coeff):
        ctx.save_for_backward(coeff)
        return detached_used.clone()

    @staticmethod
    def backward(ctx, grad_output):
        coeff, = ctx.saved_tensors
        grad_ground = torch.where(coeff == 0, 0.0, grad_output.to(coeff.dtype) * coeff)
        return None, grad_ground, None


def _diagonal_only_distance(points, p, q, power):
    if points.shape[1] != 2:
        raise ValueError("Diagonal projection requires point arrays of shape (n, 2).")
    gap = (points[:, 1] - points[:, 0]).abs()
    low, high = (x.item() for x in torch.aminmax(gap.detach()))
    if high == 0.0:
        return gap.sum()
    if low == 0.0:
        low = gap.detach().masked_fill(gap == 0.0, torch.inf).min().item()

    # Reserve exponent range for diagonal projection, the sum of n powers,
    # its p-th root and ratios between costs in the ordinary Torch backward.
    log_factor = 1.0 / q - 1.0
    extent = max(abs(math.log2(low)), abs(math.log2(high))) + abs(log_factor)
    budget = 0.5 * math.log2(torch.finfo(gap.dtype).max)
    if (extent + math.log2(len(gap))) * max(p, 1.0 / p, 1.0) < budget:
        if q < 1.0:
            costs = _distance_to_diagonal(points, q=q)
        else:
            costs = gap if q == 1.0 else gap * (2.0 ** log_factor)
        return _cost_power(costs, p).sum() if power else torch.linalg.vector_norm(costs, ord=p)

    from ._distance_matching import matched_distance

    return matched_distance(points[:0], points[:0], points, p, q, power)


def _needs_wide_costs(x, y, p, q):
    # Bound the powers formed by cdist and the transport objective, including
    # the smallest difference between adjacent input coordinates.
    info = torch.finfo(x.dtype)
    q_power = q if math.isfinite(q) else 1.0
    budget = (math.log2(info.max) - math.log2(len(x) + len(y)) - 3.0)
    budget /= max(p, q_power, 1.0)
    budget -= max(1.0 / q - 1.0, 0.0)
    low = -budget - math.log2(info.eps)
    if low >= 0:
        return True
    if x.device.type == "cpu":
        # Exponents are zero at zero, which cannot overflow or underflow.
        for points in (x, y):
            exponents = np.frexp(points.detach().resolve_neg().numpy())[1]
            if exponents.min() < low or exponents.max() > budget:
                return True
        return False

    def outside(points):
        magnitude = points.abs()
        return ((magnitude >= 2.0 ** (budget - 1.0))
                | ((magnitude > 0) & (magnitude < 2.0 ** low))).any()

    return bool(outside(x) | outside(y))


def wasserstein_distance(
    x: TensorLike2D,
    y: TensorLike2D,
    *,
    dim: int | None = None,
    p: float = 2.0,
    q: float = 2.0,
    num_iter_max: int = 10000,
    return_pth_power: bool = False,
) -> torch.Tensor:
    """Compute a differentiable p-Wasserstein distance with optimal matching to the diagonal.

    Notes
    - If `x`/`y` have 9 or 11 columns, they are interpreted as
      CubicalRipser rows `[dim, birth, death, ...]` and converted internally
      to GUDHI-style `(birth, death)` pairs.
    - If `dim` is set for CubicalRipser inputs, only that homology dimension
      is used.
    - Non-finite birth/death pairs are dropped.
    - Uses POT's `ot.emd` when both filtered diagrams contain points. When the
      tolerance of that solver could affect the result, the matching is found
      with SciPy's `linear_sum_assignment` instead.
    - Ground metric is Minkowski-`q`, and cost is `||x_i - y_j||_q^p`.
    - Returns `W_p` by default (i.e. `(OT_cost)^(1/p)`).
    """

    x_points = _extract_ot_points(x, name="x", dim=dim)
    y_points = _extract_ot_points(y, name="y", dim=dim)

    if x_points.shape[1] != y_points.shape[1]:
        raise ValueError(
            f"`x` and `y` must have the same point dimension, got "
            f"{x_points.shape[1]} and {y_points.shape[1]}."
        )
    if x_points.device != y_points.device:
        raise ValueError("`x` and `y` must be on the same device.")

    if not (p > 0 and math.isfinite(p)):
        raise ValueError("`p` must be positive and finite.")
    if not q > 0:
        raise ValueError("`q` must be positive.")
    if num_iter_max <= 0:
        raise ValueError("`num_iter_max` must be a positive integer.")

    common_dtype = torch.promote_types(x_points.dtype, y_points.dtype)
    if common_dtype in (torch.float16, torch.bfloat16):
        common_dtype = torch.float32
    x_points = x_points.to(dtype=common_dtype)
    y_points = y_points.to(dtype=common_dtype)

    n = x_points.shape[0]
    m = y_points.shape[0]
    if n == 0 and m == 0:
        return x_points.sum() + y_points.sum()
    if n == 0 or m == 0:
        points, empty = (x_points, y_points) if n else (y_points, x_points)
        return _diagonal_only_distance(points, p, q, return_pth_power) + empty.sum()

    wide = x_points.shape[1] == 2 and _needs_wide_costs(x_points, y_points, p, q)
    if wide:
        from ._distance_matching import matched_distance

        plan = wide_matching(
            x_points.detach().cpu().resolve_neg().numpy(),
            y_points.detach().cpu().resolve_neg().numpy(),
            p, q, int(num_iter_max),
        )
        if plan is not None:
            ix, iy = (torch.as_tensor(idx, device=x_points.device, dtype=torch.long) for idx in plan)
            x_diagonal = torch.ones(n, device=x_points.device, dtype=torch.bool)
            y_diagonal = torch.ones(m, device=y_points.device, dtype=torch.bool)
            x_diagonal[ix] = False
            y_diagonal[iy] = False
            diagonal = torch.cat((x_points[x_diagonal], y_points[y_diagonal]))
            return matched_distance(x_points[ix], y_points[iy], diagonal, p, q, return_pth_power)

    need_grad = torch.is_grad_enabled() and (x_points.requires_grad or y_points.requires_grad)
    # Keep direct dense differentiation on small or O(n + m) narrow matrices to
    # avoid replay indexing overhead when dense autograd storage is already tiny.
    if need_grad and (n * m <= 16384 or min(n, m) <= 2):
        cost_matrix = torch.zeros(
            (n + 1, m + 1),
            dtype=common_dtype,
            device=x_points.device,
        )
        cost_matrix[:n, :m] = torch.cdist(
            x_points, y_points, p=float(q), compute_mode="donot_use_mm_for_euclid_dist"
        )
        cost_matrix[:n, m] = _distance_to_diagonal(x_points, q=q)
        cost_matrix[n, :m] = _distance_to_diagonal(y_points, q=q)
        cost_matrix = _cost_power(cost_matrix, p)
        if wide:
            zero = cost_matrix[:n, :m] == 0
            lost = ((zero & (x_points[:, None, 0] != y_points[:, 0])).any()
                    | (zero & (x_points[:, None, 1] != y_points[:, 1])).any()
                    | ((cost_matrix[:n, m] == 0) & (x_points[:, 0] != x_points[:, 1])).any()
                    | ((cost_matrix[n, :m] == 0) & (y_points[:, 0] != y_points[:, 1])).any())
            if bool(lost | ~torch.isfinite(cost_matrix).all()):
                raise FloatingPointError(
                    "The transport costs exceed the available precision and the optimal "
                    "matching could not be verified at these coordinate scales."
                )
            warnings.warn(
                "Transport costs span a wide range. The matching and its gradients "
                "may be inaccurate.", RuntimeWarning, stacklevel=2,
            )
        rows_np, cols_np, mass_np = transport_plan(
            cost_matrix.detach().cpu().resolve_neg().numpy(), int(num_iter_max)
        )
        rows = torch.as_tensor(rows_np, device=cost_matrix.device)
        cols = torch.as_tensor(cols_np, device=cost_matrix.device)
        used = cost_matrix[rows, cols].to(device="cpu", dtype=torch.float64)
        distance_p = (used @ torch.as_tensor(mass_np)).to(cost_matrix)
        return distance_p if return_pth_power else _cost_power(distance_p, 1.0 / p)

    # Pass x_points and y_points directly under torch.no_grad() so reverse-mode
    # graph construction is disabled while forward-mode dual tensors still raise
    # cdist's NotImplementedError instead of silently dropping tangents.
    with torch.no_grad():
        ground_matrix = torch.zeros(
            (n + 1, m + 1),
            dtype=common_dtype,
            device=x_points.device,
        )
        # The matrix-multiplication Euclidean kernel subtracts squared absolute
        # coordinates and can lose the entire distance after a common translation.
        ground_matrix[:n, :m] = torch.cdist(
            x_points, y_points, p=float(q), compute_mode="donot_use_mm_for_euclid_dist"
        )
        ground_matrix[:n, m] = _distance_to_diagonal(x_points, q=q)
        ground_matrix[n, :m] = _distance_to_diagonal(y_points, q=q)
        keep_ground_for_pow = need_grad and p not in (1.0, 2.0)
        cost_matrix = _cost_power(ground_matrix, p)
        if not keep_ground_for_pow:
            del ground_matrix
        if wide:
            # A zero cost is valid only at identical endpoints or on the diagonal.
            # Solving with a nonfinite matrix can produce a spurious zero result.
            zero = cost_matrix[:n, :m] == 0
            lost = ((zero & (x_points[:, None, 0] != y_points[:, 0])).any()
                    | (zero & (x_points[:, None, 1] != y_points[:, 1])).any()
                    | ((cost_matrix[:n, m] == 0) & (x_points[:, 0] != x_points[:, 1])).any()
                    | ((cost_matrix[n, :m] == 0) & (y_points[:, 0] != y_points[:, 1])).any())
            if bool(lost | ~torch.isfinite(cost_matrix).all()):
                raise FloatingPointError(
                    "The transport costs exceed the available precision and the optimal "
                    "matching could not be verified at these coordinate scales."
                )
            warnings.warn(
                "Transport costs span a wide range. The matching and its gradients "
                "may be inaccurate.", RuntimeWarning, stacklevel=2,
            )

        rows_np, cols_np, mass_np = transport_plan(
            cost_matrix.cpu().resolve_neg().numpy(), int(num_iter_max)
        )
        rows = torch.as_tensor(rows_np, device=x_points.device, dtype=torch.long)
        cols = torch.as_tensor(cols_np, device=x_points.device, dtype=torch.long)
        detached_used = cost_matrix[rows, cols]
        del cost_matrix

        selected_coeff = None
        if keep_ground_for_pow:
            if p < 1.0:
                zmask = ground_matrix == 0
                deriv = ground_matrix.masked_fill(zmask, 1.0).pow(p - 1.0).masked_fill(zmask, 0.0)
            else:
                deriv = ground_matrix.pow(p - 1.0)
            selected_coeff = p * deriv[rows, cols]
            del ground_matrix, deriv

    # The plan is constant near the input, so gradients pass only through its
    # selected O(n + m) active entries instead of the dense (n + 1) x (m + 1) matrix.
    if need_grad:
        real = (rows < n) & (cols < m)
        x_diag = (rows < n) & (cols == m)
        y_diag = (rows == n) & (cols < m)
        parts = []
        positions = []
        if bool(real.any()):
            real_ground = torch.cdist(
                x_points[rows[real], None, :],
                y_points[cols[real], None, :],
                p=float(q),
                compute_mode="donot_use_mm_for_euclid_dist",
            ).reshape(-1)
            parts.append(real_ground)
            positions.append(real.nonzero()[:, 0])
        if bool(x_diag.any()):
            x_d = (_distance_to_diagonal(x_points, q=q)[rows[x_diag]]
                   if q < 1.0 else _distance_to_diagonal(x_points[rows[x_diag]], q=q))
            parts.append(x_d)
            positions.append(x_diag.nonzero()[:, 0])
        if bool(y_diag.any()):
            y_d = (_distance_to_diagonal(y_points, q=q)[cols[y_diag]]
                   if q < 1.0 else _distance_to_diagonal(y_points[cols[y_diag]], q=q))
            parts.append(y_d)
            positions.append(y_diag.nonzero()[:, 0])
        anchor = x_points[:0].sum() + y_points[:0].sum()
        replayed_ground = detached_used.new_zeros(len(rows)) + anchor
        if parts:
            replayed_ground = replayed_ground.index_copy(0, torch.cat(positions), torch.cat(parts))
        if p == 1.0:
            selected_coeff = torch.ones_like(detached_used)
            selected_coeff = selected_coeff.masked_fill((rows == n) & (cols == m), 0.0)
        elif p == 2.0:
            selected_coeff = 2.0 * replayed_ground.detach()
        used_val = _AttachSelectedGrad.apply(detached_used, replayed_ground, selected_coeff)
    else:
        used_val = detached_used

    # Sum in float64 on the CPU, which also serves devices without float64.
    used = used_val.to(device="cpu", dtype=torch.float64)
    distance_p = (used @ torch.as_tensor(mass_np)).to(dtype=common_dtype, device=x_points.device)
    return distance_p if return_pth_power else _cost_power(distance_p, 1.0 / p)


__all__ = ["wasserstein_distance"]
