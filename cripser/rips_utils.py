# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""Vietoris-Rips persistence utilities based on GUDHI.

The main entry point is :func:`compute_ph`, which returns a CubicalRipser-like
PH table by default:

``[dim, birth, death, b0, b1, b2, d0, d1, d2]``

This makes outputs directly compatible with existing utilities such as
``cripser.distance.wasserstein_distance`` and
``cripser.vectorization.persistence_image``.
"""

from __future__ import annotations

from typing import Any, Sequence, Union

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None  # type: ignore[assignment]

try:
    import gudhi
except ModuleNotFoundError:
    gudhi = None  # type: ignore[assignment]


ArrayLike = Union[np.ndarray, Sequence[float], Sequence[Sequence[float]]]


def _require_gudhi() -> None:
    if gudhi is None:
        raise ImportError("gudhi is required for Vietoris-Rips persistence.")


def _parse_location(location: str | bool) -> bool:
    if isinstance(location, bool):
        return location
    text = str(location).strip().lower()
    if text in {"yes", "y", "true", "1"}:
        return True
    if text in {"no", "n", "false", "0"}:
        return False
    raise ValueError("`location` must be one of {'yes', 'no'} or a boolean.")


def _edge_lengths(points, edges):
    diff = points[edges[:, 0]] - points[edges[:, 1]]
    if isinstance(points, np.ndarray):
        return np.linalg.norm(diff, ord=2, axis=1)
    return torch.linalg.vector_norm(diff, ord=2, dim=1)


def _normalize_point_cloud(
    point_cloud: ArrayLike | "torch.Tensor",
) -> tuple[np.ndarray, Any]:
    if torch is not None and isinstance(point_cloud, torch.Tensor):
        if point_cloud.ndim != 2:
            raise ValueError(
                f"`point_cloud` must have shape (n_points, dim), got {tuple(point_cloud.shape)}."
            )
        if point_cloud.shape[0] == 0:
            raise ValueError("`point_cloud` must contain at least one point.")
        points = point_cloud
        if not points.is_floating_point():
            points = points.to(dtype=torch.float64)
        points_np = points.detach().to(device="cpu", dtype=torch.float64).numpy()
        return points_np, points

    points_np = np.asarray(point_cloud, dtype=np.float64)
    if points_np.ndim != 2:
        raise ValueError(
            f"`point_cloud` must have shape (n_points, dim), got {tuple(points_np.shape)}."
        )
    if points_np.shape[0] == 0:
        raise ValueError("`point_cloud` must contain at least one point.")
    return points_np, points_np


def _build_rows(points, generators, maxdim, include_location):
    """Fill birth/death values and generator indices in GUDHI's row order."""
    regular_0, regular_higher, essential_0, essential_higher = generators
    is_numpy = isinstance(points, np.ndarray)
    full = np.full if is_numpy else points.new_full
    concatenate = np.concatenate if is_numpy else torch.cat
    n_cols = 9 if include_location else 3
    rows, diagrams, pairing = [], [], []

    for dim in range(maxdim + 1):
        if dim == 0:
            finite = np.asarray(regular_0, dtype=np.int64).reshape(-1, 3)
            essential = np.asarray(essential_0, dtype=np.int64).reshape(-1)
        else:
            i = dim - 1
            finite = np.asarray(regular_higher[i] if i < len(regular_higher) else [],
                                dtype=np.int64).reshape(-1, 4)
            essential = np.asarray(essential_higher[i] if i < len(essential_higher) else [],
                                   dtype=np.int64).reshape(-1, 2)

        if is_numpy:
            pairing.append({"finite": finite.copy(), "essential": essential.copy()})
        else:
            finite = torch.as_tensor(finite, device=points.device)
            essential = torch.as_tensor(essential, device=points.device)
            pairing.append({"finite": finite, "essential": essential})

        n_finite = len(finite)
        n = n_finite + len(essential)
        diagram = full((n, 2), float("inf"))
        diagrams.append(diagram)
        if n == 0:
            continue

        # H0 is born on one vertex. Higher generators are born on an edge.
        birth_width = 1 if dim == 0 else 2
        death_edges = finite[:, birth_width:]
        if dim == 0:
            diagram[:, 0] = 0.0
        else:
            if n_finite:
                diagram[:n_finite, 0] = _edge_lengths(points, finite[:, :2])
            if len(essential):
                diagram[n_finite:, 0] = _edge_lengths(points, essential)
        if n_finite:
            diagram[:n_finite, 1] = _edge_lengths(points, death_edges)

        table = full((n, n_cols), -1.0)
        table[:, 0] = dim
        if include_location:
            table[:n_finite, 3 : 3 + birth_width] = finite[:, :birth_width]
            table[n_finite:, 3 : 3 + birth_width] = essential.reshape(-1, birth_width)
            table[:n_finite, 6:8] = death_edges
        table[:, 1:3] = diagram
        rows.append(table)

    ph = concatenate(rows) if rows else full((0, n_cols), 0.0)
    return ph, diagrams, pairing


def _compute_rips_ph(
    point_cloud: ArrayLike | "torch.Tensor",
    *,
    maxdim: int,
    p: float,
    max_edge_length: float | None,
    homology_coeff_field: int,
    min_persistence: float,
    include_location: bool,
) -> tuple[Any, list[Any], list[dict[str, Any]]]:
    _require_gudhi()
    if maxdim < 0:
        raise ValueError(f"`maxdim` must be non-negative, got {maxdim}.")
    if p <= 0:
        raise ValueError(f"`p` must be positive, got {p}.")
    if float(p) != 2.0:
        raise ValueError("GUDHI RipsComplex pairings are Euclidean; only `p=2` is supported.")
    if homology_coeff_field <= 1:
        raise ValueError("`homology_coeff_field` must be > 1.")
    if max_edge_length is not None and max_edge_length <= 0:
        raise ValueError("`max_edge_length` must be positive when provided.")

    points_np, points_data = _normalize_point_cloud(point_cloud)

    rips_kwargs: dict[str, float] = {}
    if max_edge_length is not None:
        rips_kwargs["max_edge_length"] = float(max_edge_length)
    simplex_tree = gudhi.RipsComplex(points=points_np, **rips_kwargs).create_simplex_tree(
        max_dimension=maxdim + 1
    )
    simplex_tree.persistence(
        homology_coeff_field=int(homology_coeff_field),
        min_persistence=float(min_persistence),
    )

    return _build_rows(points_data, simplex_tree.flag_persistence_generators(), maxdim, include_location)


def compute_ph(
    point_cloud: ArrayLike | "torch.Tensor",
    *,
    maxdim: int = 1,
    p: float = 2.0,
    max_edge_length: float | None = None,
    homology_coeff_field: int = 2,
    min_persistence: float = 0.0,
    location: str | bool = "yes",
) -> np.ndarray | "torch.Tensor":
    """Compute Vietoris-Rips PH with a CubicalRipser-compatible tabular output.

    Parameters
    - point_cloud:
      Point-cloud array/tensor with shape `(n_points, ambient_dim)`.
    - maxdim:
      Maximum homology dimension to compute.
    - p:
      Metric exponent used when converting generator edges to birth/death values.
      For GUDHI-backed Rips pairings this must be `2`.
    - max_edge_length:
      Optional edge threshold for Rips construction.
    - homology_coeff_field:
      Field characteristic used by GUDHI persistence computation.
    - min_persistence:
      Minimum persistence threshold forwarded to GUDHI.
    - location:
      `"yes"`/`True` returns 9 columns:
      `[dim, birth, death, b0, b1, b2, d0, d1, d2]`.
      `"no"`/`False` returns only `[dim, birth, death]`.

    Returns
    - NumPy array (for NumPy-like input) or torch tensor (for torch input).
      Birth/death columns remain differentiable for torch input.
    """
    include_location = _parse_location(location)
    ph, _, _ = _compute_rips_ph(
        point_cloud,
        maxdim=int(maxdim),
        p=float(p),
        max_edge_length=max_edge_length,
        homology_coeff_field=int(homology_coeff_field),
        min_persistence=float(min_persistence),
        include_location=include_location,
    )
    return ph


compute_ph_rips = compute_ph


class VietorisRipsComplex:
    """Stateful wrapper around :func:`compute_ph`.

    After calling the instance:
    - ``self.diagram`` stores per-dimension `(birth, death)` arrays/tensors.
    - ``self.pairing`` stores per-dimension generator indices:
      ``{"finite": ..., "essential": ...}``.
    """

    def __init__(
        self,
        max_dimension: int = 1,
        p: float = 2.0,
        max_edge_length: float | None = None,
        *,
        homology_coeff_field: int = 2,
        min_persistence: float = 0.0,
        location: str | bool = "yes",
    ) -> None:
        self.dim = int(max_dimension)
        self.p = float(p)
        self.max_edge_length = max_edge_length
        self.homology_coeff_field = int(homology_coeff_field)
        self.min_persistence = float(min_persistence)
        self.location = location
        self.pairing: list[dict[str, Any]] = []
        self.diagram: list[Any] = []

    def __call__(self, point_cloud: ArrayLike | "torch.Tensor") -> np.ndarray | "torch.Tensor":
        include_location = _parse_location(self.location)
        ph, diagrams, pairing = _compute_rips_ph(
            point_cloud,
            maxdim=self.dim,
            p=self.p,
            max_edge_length=self.max_edge_length,
            homology_coeff_field=self.homology_coeff_field,
            min_persistence=self.min_persistence,
            include_location=include_location,
        )
        self.diagram = diagrams
        self.pairing = pairing
        return ph


__all__ = ["compute_ph", "compute_ph_rips", "VietorisRipsComplex"]
