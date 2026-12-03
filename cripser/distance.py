"""Differentiable Wasserstein distance utilities based on POT."""

from __future__ import annotations

import math
from typing import Sequence, Union

import ot
import torch


TensorLike2D = Union[torch.Tensor, Sequence[float], Sequence[Sequence[float]]]


def _as_2d_tensor(data: TensorLike2D, *, name: str) -> torch.Tensor:
    points = data if isinstance(data, torch.Tensor) else torch.as_tensor(data)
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
        finite = torch.isfinite(pairs).all(dim=1)
        keep = keep & finite
        return pairs[keep]

    # GUDHI-style diagram: (birth, death)
    if points.shape[1] == 2:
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
    - Uses POT's `ot.emd2` when both filtered diagrams contain points.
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
        costs = _distance_to_diagonal(points, q=q)
        if return_pth_power:
            distance = _cost_power(costs, p).sum()
        else:
            distance = torch.linalg.vector_norm(costs, ord=p)
        return distance + empty.sum()

    cost_matrix = torch.zeros(
        (n + 1, m + 1),
        dtype=common_dtype,
        device=x_points.device,
    )
    # The matrix-multiplication Euclidean kernel subtracts squared absolute
    # coordinates and can lose the entire distance after a common translation.
    cost_matrix[:n, :m] = torch.cdist(
        x_points, y_points, p=float(q), compute_mode="donot_use_mm_for_euclid_dist"
    )
    cost_matrix[:n, m] = _distance_to_diagonal(x_points, q=q)
    cost_matrix[n, :m] = _distance_to_diagonal(y_points, q=q)
    cost_matrix = _cost_power(cost_matrix, p)

    a = cost_matrix.new_ones(n + 1)
    a[-1] = m
    b = cost_matrix.new_ones(m + 1)
    b[-1] = n

    distance_p = ot.emd2(
        a,
        b,
        cost_matrix,
        numItermax=int(num_iter_max),
    )
    if not isinstance(distance_p, torch.Tensor):
        raise RuntimeError(
            "POT did not return a torch.Tensor. Ensure POT torch backend is available."
        )

    distance_p = torch.clamp_min(distance_p, 0.0)
    return distance_p if return_pth_power else _cost_power(distance_p, 1.0 / p)


__all__ = ["wasserstein_distance"]
