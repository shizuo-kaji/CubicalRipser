# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""Curves and summary statistics of persistence diagrams, and of images directly.

Every function takes NumPy arrays or torch tensors and returns the same kind. With a
tensor the result is differentiable, so it can be part of a loss.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Iterable, Sequence

import numpy as np

from ._cripser import eulerCurve, landscapeCandidates  # type: ignore
from .utils import _INF_CUTOFF, _is_tensor
from .vectorization import (
    _TABLE_CHUNK,
    _default_dims_from_numpy,
    _dim_mask,
    _in_dims_mask,
    _numpy_table_3col,
    _resolve_torch_float_dtype,
    _sums_at,
    _validate_homology_dims,
    _work_precision,
)

if TYPE_CHECKING:
    import torch

    PHTable = np.ndarray | Sequence[Sequence[float]] | torch.Tensor

# Intervals in the first and the largest block when searching the largest landscape functions.
_LANDSCAPE_BLOCKS = (256, 4096)

#: Names of the columns of :func:`persistence_statistics`.
PERSISTENCE_STATISTICS = tuple(
    f"{quantity}_{statistic}"
    for quantity in ("birth", "death", "midpoint", "lifetime")
    for statistic in ("mean", "std", "median", "iqr", "range", "p10", "p25", "p75", "p90")
) + ("count", "entropy", "lifetime_max", "lifetime_sum")


def _split_table(ph: "PHTable", homology_dims: Sequence[int] | None):
    """The 3-column table without its gradient, and the selected homology dimensions."""
    table = _numpy_table_3col(ph)
    selected = _validate_homology_dims(
        homology_dims,
        default_dims=() if homology_dims is not None else _default_dims_from_numpy(table[:, 0]),
    )
    return table, selected


def _usable_dim_mask(table: np.ndarray, dim: int) -> np.ndarray:
    return _dim_mask(table[:, 0], dim) & ~np.isnan(table[:, 1]) & ~np.isnan(table[:, 2])


def _finite_dim_mask(table: np.ndarray, dim: int) -> np.ndarray:
    return (
        _dim_mask(table[:, 0], dim)
        & (np.abs(table[:, 1]) < _INF_CUTOFF)
        & (np.abs(table[:, 2]) < _INF_CUTOFF)
    )


def _take(ph: "PHTable", table: np.ndarray, rows: np.ndarray, column: int):
    """Entries of a column, with their gradient for a tensor."""
    if not _is_tensor(ph):
        return table[rows, column]
    import torch

    return _work_precision(ph[torch.from_numpy(rows).to(device=ph.device), column])


def _constant(values: np.ndarray, like):
    """`values` as the kind of array that `like` is."""
    if isinstance(like, np.ndarray):
        return values
    import torch

    # Change the type first: Metal cannot take a float64 tensor, even to convert it.
    return torch.from_numpy(values).to(dtype=like.dtype).to(device=like.device)


def _stack(channels: list, ph: Any, dtype: Any | None):
    if not _is_tensor(ph):
        return np.stack(channels).astype(np.float32 if dtype is None else dtype, copy=False)
    import torch

    return torch.stack(channels).to(dtype=_resolve_torch_float_dtype(dtype, fallback=ph.dtype))


def _range_of(low: float, high: float) -> tuple[float, float]:
    return (low, high) if low < high else (low - 0.5, high + 0.5)


def _curve_range_dims(table: np.ndarray, dims: tuple[int, ...]) -> tuple[float, float] | None:
    """The smallest and the largest finite birth or death across `dims`."""
    low = np.inf
    high = -np.inf
    n = table.shape[0]
    for start in range(0, n, _TABLE_CHUNK):
        blk = table[start:min(n, start + _TABLE_CHUNK)]
        usable = _in_dims_mask(blk[:, 0], dims) & ~np.isnan(blk[:, 1]) & ~np.isnan(blk[:, 2])
        if not np.any(usable):
            continue
        ends = blk[usable, 1:3]
        ends = ends[np.abs(ends) < _INF_CUTOFF]
        if ends.size:
            b_lo = float(ends.min())
            b_hi = float(ends.max())
            if b_lo < low:
                low = b_lo
            if b_hi > high:
                high = b_hi
    return (low, high) if low <= high else None


def _edges(value_range: tuple[float, float], n_bins: int) -> np.ndarray:
    if n_bins < 1:
        raise ValueError("`n_bins` must be >= 1.")
    low, high = (float(v) for v in value_range)
    if not (np.isfinite([low, high, high - low]).all() and low < high):
        raise ValueError("`value_range` must be finite and satisfy min < max.")
    edges = np.linspace(low, high, n_bins + 1)
    if not np.all(np.diff(edges) > 0):
        raise ValueError("`value_range` is too short for this many bins.")
    return edges


def _centers(edges: np.ndarray) -> np.ndarray:
    return 0.5 * edges[:-1] + 0.5 * edges[1:]  # The sum of two edges could overflow.


def _table_edges(table: np.ndarray, dims: tuple[int, ...], value_range, n_bins: int) -> np.ndarray:
    if value_range is None:
        value_range = _curve_range_dims(table, dims)
        if value_range is None:
            raise ValueError("No finite PH pairs available to estimate the range of a curve.")
        value_range = _range_of(*value_range)
    return _edges(value_range, n_bins)


def _grid_searchsorted(grid: np.ndarray, values: np.ndarray, *, side: str) -> np.ndarray:
    """Exact `np.searchsorted(grid, values, side=side)` accelerated on large uniform grids."""
    m = grid.size
    n = values.size
    if m < 32 or n < 65536:
        return np.searchsorted(grid, values, side=side)
    g0 = float(grid[0])
    gm = float(grid[-1])
    scale = (m - 1) / (gm - g0)
    if not np.isfinite(scale) or scale <= 0.0:
        return np.searchsorted(grid, values, side=side)
    out = np.empty(n, dtype=np.int64)
    chunk = 65536
    for start in range(0, n, chunk):
        stop = min(n, start + chunk)
        v_blk = values[start:stop]
        idx = out[start:stop]
        with np.errstate(over="ignore", invalid="ignore"):
            scaled = (v_blk - g0) * scale
        in_span = (scaled >= 0.0) & (scaled < float(m - 1))
        idx[in_span] = scaled[in_span].astype(np.int64) + 1
        if side == "right":
            idx[~in_span] = np.where(v_blk[~in_span] < g0, 0, m)
            mid = (idx > 0) & (idx < m)
            ok = np.empty(v_blk.size, dtype=bool)
            ok[~mid] = np.where(idx[~mid] == 0, v_blk[~mid] < g0, v_blk[~mid] >= gm)
            if np.any(mid):
                im = idx[mid]
                vm = v_blk[mid]
                ok[mid] = (grid[im - 1] <= vm) & (vm < grid[im])
        else:
            idx[~in_span] = np.where(v_blk[~in_span] <= g0, 0, m)
            mid = (idx > 0) & (idx < m)
            ok = np.empty(v_blk.size, dtype=bool)
            ok[~mid] = np.where(idx[~mid] == 0, v_blk[~mid] <= g0, v_blk[~mid] > gm)
            if np.any(mid):
                im = idx[mid]
                vm = v_blk[mid]
                ok[mid] = (grid[im - 1] < vm) & (vm <= grid[im])
        if not ok.all():
            bad = ~ok
            idx[bad] = np.searchsorted(grid, v_blk[bad], side=side)
    return out


def fit_curves(
    diagrams: "PHTable" | Iterable["PHTable"],
    *,
    homology_dims: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Choose a common range for the curves of a dataset.

    Curves are comparable only on the same range. Fit it once, on the training
    samples, and pass it on for every sample:

    >>> settings = cripser.fit_curves(train, homology_dims=(0, 1))
    >>> curves = [cripser.betti_curve(ph, **settings) for ph in diagrams]
    >>> landscapes = [cripser.persistence_landscape(ph, **settings) for ph in diagrams]

    Parameters
    - diagrams:
      PH tables with columns `[dim, birth, death, ...]`, as NumPy arrays or torch
      tensors: any iterable, such as a list or a generator, or a single table.
    - homology_dims:
      Dimensions to include. Defaults to those with an interval in some diagram.

    Returns
    - settings:
      A dict of plain numbers: `homology_dims`, and `value_range`, from the smallest to
      the largest finite birth or death.
    """
    if getattr(diagrams, "ndim", None) == 2:
        diagrams = [diagrams]
    selected = None if homology_dims is None else _validate_homology_dims(homology_dims, default_dims=())
    found: set[int] = set()
    seen_small = 0
    low = np.inf
    high = -np.inf
    has_range = False
    for ph in diagrams:
        if _is_tensor(ph):
            if not ph.is_floating_point():
                raise TypeError(f"Expected floating-point PH tensor, got dtype {ph.dtype}.")
            if ph.ndim != 2 or ph.shape[1] < 3:
                raise ValueError("`ph` must be a 2D array with at least 3 columns.")
            n = int(ph.shape[0])
            source_is_sliceable = True
        elif isinstance(ph, np.ndarray):
            if ph.ndim != 2 or ph.shape[1] < 3:
                raise ValueError("`ph` must be a 2D array with at least 3 columns.")
            n = int(ph.shape[0])
            source_is_sliceable = True
        else:
            ph = _numpy_table_3col(ph)
            n = int(ph.shape[0])
            source_is_sliceable = False
        for start in range(0, n, _TABLE_CHUNK):
            stop = min(n, start + _TABLE_CHUNK)
            if source_is_sliceable:
                blk = _numpy_table_3col(ph[start:stop, :3])
            else:
                blk = ph[start:stop]
            not_nan = ~np.isnan(blk[:, 1]) & ~np.isnan(blk[:, 2])
            if selected is None:
                usable = (
                    (blk[:, 0] >= -9223372036854775808.0)
                    & (blk[:, 0] < 9223372036854775808.0)
                    & not_nan
                )
                if not np.any(usable):
                    continue
                vals = blk[usable, 0].astype(np.int64)
                v_lo, v_hi = int(vals.min()), int(vals.max())
                if 0 <= v_lo and v_hi < 64:
                    for d in np.flatnonzero(np.bincount(vals)).tolist():
                        seen_small |= 1 << d
                else:
                    found.update(np.unique(vals).tolist())
            else:
                usable = _in_dims_mask(blk[:, 0], selected) & not_nan
                if not np.any(usable):
                    continue
            ends = blk[usable, 1:3]
            ends = ends[np.abs(ends) < _INF_CUTOFF]
            if ends.size:
                b_lo = float(ends.min())
                b_hi = float(ends.max())
                if b_lo < low:
                    low = b_lo
                if b_hi > high:
                    high = b_hi
                has_range = True
    if not has_range:
        raise ValueError("No finite PH pairs available to estimate the range of a curve.")
    if selected is None:
        for d in range(64):
            if (seen_small >> d) & 1:
                found.add(d)
    return {
        "homology_dims": tuple(sorted(found)) if selected is None else selected,
        "value_range": _range_of(low, high),
    }


def betti_curve(
    ph: "PHTable",
    *,
    homology_dims: Sequence[int] | None = None,
    value_range: tuple[float, float] | None = None,
    n_bins: int = 32,
    average: bool = True,
    dtype: Any | None = None,
) -> np.ndarray | "torch.Tensor":
    """Compute the Betti curves of a persistence diagram: the numbers of intervals at each value.

    Infinite intervals count too. An interval `[birth, death)` contains its birth
    and not its death.

    Parameters
    - ph:
      PH pairs with columns `[dim, birth, death, ...]`, as an array or a torch tensor.
    - homology_dims:
      Dimensions to include. Defaults to those observed in `ph`.
    - value_range:
      The range `(min, max)` of filtration values, divided into `n_bins` equal bins.
      Defaults to the smallest and the largest finite birth or death. It then differs
      between diagrams; use `fit_curves` for a dataset or a loss.
    - n_bins:
      Number of bins.
    - average:
      If `True` (default), the mean of the curve over each bin. It misses no interval,
      however short, and is differentiable with respect to births and deaths. If
      `False`, the value at the center of each bin, an integer; it has no gradient.
    - dtype:
      Output dtype. Defaults to `float32` for an array, and to that of `ph` for a tensor.

    Returns
    - curves:
      Array or tensor of shape `(len(homology_dims), n_bins)`.
    """
    table, selected = _split_table(ph, homology_dims)
    edges = _table_edges(table, selected, value_range, n_bins)
    centers = _centers(edges)
    channels = []
    for dim in selected:
        of_dim = np.flatnonzero(_usable_dim_mask(table, dim))
        level = np.zeros(n_bins, dtype=np.int64)
        partial = []
        for column, sign in ((1, 1), (2, -1)):
            ends = table[of_dim, column]
            # An endpoint counts in full from bin `first` on, and in part in the one before.
            if average:
                first = _grid_searchsorted(edges, ends, side="right")
                inside = (first > 0) & (first <= n_bins)
                partial.append((sign, of_dim[inside], column, first[inside]))
            else:
                first = _grid_searchsorted(centers, ends, side="left")
            level += sign * np.cumsum(np.bincount(first, minlength=n_bins + 2)[:n_bins])
        curve = _constant(level.astype(np.float64), _take(ph, table, of_dim[:0], 1))
        for sign, at, column, first in partial:
            ends = _take(ph, table, at, column)
            width = _constant(edges[first] - edges[first - 1], ends)
            after = (_constant(edges[first], ends) - ends) / width
            curve = curve + sign * _sums_at(first - 1, after, n_bins)
        channels.append(curve)
    return _stack(channels, ph, dtype)


def _landscape_rows(births: np.ndarray, deaths: np.ndarray, at: np.ndarray, n_layers: int):
    """The intervals with the largest `min(t - birth, death - t)` at each t, -1 for none."""
    best = np.zeros((at.size, n_layers))
    chosen = np.full((at.size, n_layers), -1, dtype=np.int64)
    # The longest first: no later one is larger than half its length anywhere.
    order = np.argsort(births - deaths, kind="stable")
    start, (length, longest) = 0, _LANDSCAPE_BLOCKS
    while start < order.size:
        rows = order[start:start + length]
        start, length = start + length, min(2 * length, longest)
        open_ = np.flatnonzero(best[:, -1] < 0.5 * (deaths[rows[0]] - births[rows[0]]))
        if open_.size == 0:
            break
        t = at[open_, None]
        values = np.hstack([best[open_], np.minimum(t - births[rows], deaths[rows] - t)])
        candidates = np.hstack([chosen[open_], np.broadcast_to(rows, (open_.size, rows.size))])
        top = np.argpartition(-values, n_layers - 1, axis=1)[:, :n_layers]
        top = np.take_along_axis(
            top, np.argsort(-np.take_along_axis(values, top, axis=1), axis=1, kind="stable"), axis=1
        )
        best[open_] = np.take_along_axis(values, top, axis=1)
        chosen[open_] = np.take_along_axis(candidates, top, axis=1)
    chosen[best <= 0] = -1
    return chosen.T


def persistence_landscape(
    ph: "PHTable",
    *,
    homology_dims: Sequence[int] | None = None,
    value_range: tuple[float, float] | None = None,
    n_bins: int = 32,
    n_layers: int = 10,
    dtype: Any | None = None,
) -> np.ndarray | "torch.Tensor":
    """Compute the persistence landscape of a diagram.

    Layer `k` at the value `t` is the `k`-th largest `min(t - birth, death - t)` over
    the intervals, or 0 if fewer contain `t`: how far `t` lies inside the `k`-th
    deepest interval around it. It is in the units of the filtration values.

    Parameters
    - ph:
      PH pairs with columns `[dim, birth, death, ...]`, as an array or a torch tensor.
      Infinite intervals are left out.
    - homology_dims:
      Dimensions to include. Defaults to those observed in `ph`.
    - value_range:
      The range `(min, max)` of filtration values, divided into `n_bins` equal bins,
      as in `betti_curve`. Use `fit_curves` for a dataset or a loss.
    - n_bins:
      Number of bins; the landscape is evaluated at the center of each.
    - n_layers:
      Number of layers. The first ones describe the longest intervals; diagrams with
      many intervals of similar length need more.
    - dtype:
      Output dtype. Defaults to `float32` for an array, and to that of `ph` for a tensor.

    Returns
    - landscape:
      Array or tensor of shape `(len(homology_dims), n_layers, n_bins)`. For a tensor
      it is differentiable; each entry depends on one interval.
    """
    n_bins = int(n_bins)
    n_layers = int(n_layers)
    if n_layers < 1:
        raise ValueError("`n_layers` must be >= 1.")
    table, selected = _split_table(ph, homology_dims)
    edges = _table_edges(table, selected, value_range, n_bins)
    centers = _centers(edges)
    use_fast = (
        _LANDSCAPE_BLOCKS == (256, 4096)
        and n_layers <= 64
        and (n_bins + 1) * (n_layers + 1) <= 32768
        and table.shape[0] > max(4096, 4 * (n_bins + 1) * (n_layers + 1))
        and bool(np.all(np.diff(centers) > 0))
    )
    if use_fast and (
        not table.flags.aligned
        or any(s % table.itemsize != 0 for s in table.strides)
    ):
        table = table.copy()
    if _is_tensor(ph):
        import torch

        need_exact_ties = bool(
            ph.requires_grad
            or torch.autograd.forward_ad.unpack_dual(ph).tangent is not None
        )
    else:
        need_exact_ties = False
    channels = []
    for dim in selected:
        at: np.ndarray | None = None
        filled: np.ndarray | None = None
        if use_fast and -(1 << 63) <= dim < (1 << 63):
            cand = landscapeCandidates(
                table[:, 0], table[:, 1], table[:, 2],
                int(dim), _INF_CUTOFF, centers, n_layers,
            )
            if cand.size == 0:
                filled = cand
                at = cand
            elif not need_exact_ties:
                chosen_c = _landscape_rows(table[cand, 1], table[cand, 2], centers, n_layers).reshape(-1)
                filled = np.flatnonzero(chosen_c >= 0)
                at = cand[chosen_c[filled]]
            else:
                chosen_k1 = _landscape_rows(table[cand, 1], table[cand, 2], centers, n_layers + 1)
                valid_k1 = chosen_k1 >= 0
                safe_idx = np.where(valid_k1, chosen_k1, 0)
                b_k1 = table[cand[safe_idx], 1]
                d_k1 = table[cand[safe_idx], 2]
                heights = np.where(
                    valid_k1,
                    np.minimum(centers[None, :] - b_k1, d_k1 - centers[None, :]),
                    0.0,
                )
                has_tie = bool(np.any((heights[:-1] > 0.0) & (heights[:-1] == heights[1:])))
                if not has_tie:
                    chosen_c = chosen_k1[:n_layers].reshape(-1)
                    filled = np.flatnonzero(chosen_c >= 0)
                    at = cand[chosen_c[filled]]
        if at is None or filled is None:
            of_dim = np.flatnonzero(_finite_dim_mask(table, dim))
            chosen = _landscape_rows(table[of_dim, 1], table[of_dim, 2], centers, n_layers).reshape(-1)
            filled = np.flatnonzero(chosen >= 0)
            at = of_dim[chosen[filled]]
        births, deaths = _take(ph, table, at, 1), _take(ph, table, at, 2)
        t = _constant(centers[filled % n_bins], births)
        if _is_tensor(ph):
            import torch

            values = torch.minimum(t - births, deaths - t)
        else:
            values = np.minimum(t - births, deaths - t)
        channels.append(_sums_at(filled, values, n_layers * n_bins).reshape(n_layers, n_bins))
    return _stack(channels, ph, dtype)


# Order statistics of persistence_statistics.
_LEVELS = np.array([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])


def _statistics_numpy(births_np: np.ndarray, deaths_np: np.ndarray) -> np.ndarray:
    """The 40 summary statistics of one dimension for a NumPy PH table."""
    count = births_np.size
    position = _LEVELS * (count - 1)
    low = np.floor(position).astype(np.int64)
    high = np.minimum(low + 1, count - 1)
    frac = position - low
    kth = np.unique(np.concatenate([low, high]))

    out = np.empty(len(PERSISTENCE_STATISTICS), dtype=np.float64)
    scratch = np.empty(count, dtype=np.float64)
    lifetime_max = 0.0
    lifetime_sum = 0.0
    entropy = 0.0

    for idx in range(4):
        if idx == 0:
            q = births_np
        elif idx == 1:
            q = deaths_np
        elif idx == 2:
            q = 0.5 * (births_np + deaths_np)
        else:
            q = deaths_np - births_np

        np.copyto(scratch, q)
        scratch.partition(kth)
        lower = scratch[low]
        least, p10, p25, median, p75, p90, most = lower + frac * (scratch[high] - lower)
        mean = float(q.mean())
        span_val = float(most - least)
        if span_val > 0.0:
            np.subtract(q, mean, out=scratch)
            scratch /= span_val
            scratch *= scratch
            std = span_val * float(np.sqrt(scratch.mean()))
        else:
            std = 0.0
        base = idx * 9
        out[base:base + 9] = (
            mean, std, median, p75 - p25, span_val, p10, p25, p75, p90
        )
        if idx == 3:
            lifetime_max = float(most)
            lifetime_sum = float(q.sum())
            positive = q[q > 1e-30 * lifetime_sum]
            shares = positive / positive.sum()
            entropy = float(-(shares * np.log(shares)).sum())

    out[36] = float(count)
    out[37] = entropy
    out[38] = lifetime_max
    out[39] = lifetime_sum
    return out


def _statistics_torch(births, deaths, births_np: np.ndarray, deaths_np: np.ndarray, torch_mod: Any):
    """The 40 differentiable statistics of one dimension for a torch PH tensor."""
    count = births_np.size
    position = _LEVELS * (count - 1)
    low = np.floor(position).astype(np.int64)
    high = np.minimum(low + 1, count - 1)
    kth = np.unique(np.concatenate([low, high]))

    low_idx = np.empty((4, low.size), dtype=np.int64)
    high_idx = np.empty((4, high.size), dtype=np.int64)
    span_np = np.empty((4, 1), dtype=np.float64)
    positive: np.ndarray | None = None
    for idx in range(4):
        if idx == 0:
            q_np = births_np
        elif idx == 1:
            q_np = deaths_np
        elif idx == 2:
            q_np = 0.5 * (births_np + deaths_np)
        else:
            q_np = deaths_np - births_np
            positive = np.flatnonzero(q_np > 1e-30 * q_np.sum())
        part = np.argpartition(q_np, kth)
        low_idx[idx] = part[low]
        high_idx[idx] = part[high]
        span_np[idx, 0] = q_np[part[-1]] - q_np[part[0]]

    varied = _constant((span_np[:, 0] > 0).astype(np.float64), births)
    span = _constant(np.where(span_np > 0, span_np, 1.0), births)

    values = torch_mod.stack([births, deaths, 0.5 * (births + deaths), deaths - births])
    flat = values.reshape(-1)
    offset = count * np.arange(4)[:, None]
    lower = flat[torch_mod.from_numpy(low_idx + offset).to(device=births.device)]
    upper = flat[torch_mod.from_numpy(high_idx + offset).to(device=births.device)]
    least, p10, p25, median, p75, p90, most = (
        lower + _constant(position - low, births) * (upper - lower)
    ).T
    mean = values.mean(1)
    # The square root has no derivative at 0, for equal values. In units of the
    # span the squares neither underflow nor overflow.
    squares = ((values - mean[:, None]) / span) ** 2
    std = varied * span[:, 0] * torch_mod.sqrt(squares.mean(1) + (1.0 - varied))
    summary = torch_mod.stack(
        [mean, std, median, p75 - p25, most - least, p10, p25, p75, p90]).T.reshape(-1)

    # A share this small adds nothing, and could become 0, without a logarithm.
    assert positive is not None
    if positive.size < count:
        lifetimes = values[3][torch_mod.from_numpy(positive).to(births.device)]
    else:
        lifetimes = values[3]
    shares = lifetimes / lifetimes.sum()
    entropy = -(shares * torch_mod.log(shares)).sum()
    number = _constant(np.array(float(count)), births)
    return torch_mod.hstack([summary, torch_mod.stack([number, entropy, most[3], values[3].sum()])])


def persistence_statistics(
    ph: "PHTable",
    *,
    homology_dims: Sequence[int] | None = None,
    dtype: Any | None = None,
) -> np.ndarray | "torch.Tensor":
    """Summarize each homology dimension of a diagram by 40 statistics.

    For the births, deaths, midpoints and lifetimes of the finite intervals: mean,
    standard deviation, median, interquartile range, range, and the 10th, 25th, 75th
    and 90th percentiles. Then the number of intervals, the entropy of their shares of
    the total lifetime, the longest lifetime, and the total. `PERSISTENCE_STATISTICS`
    names them in this order.

    There is no range or resolution to choose. The statistics have different units,
    so standardize them before a method that compares them.

    Parameters
    - ph:
      PH pairs with columns `[dim, birth, death, ...]`, as an array or a torch tensor.
      Infinite intervals are left out.
    - homology_dims:
      Dimensions to include. Defaults to those observed in `ph`; fix them for a dataset.
    - dtype:
      Output dtype. Defaults to `float32` for an array, and to that of `ph` for a tensor.

    Returns
    - statistics:
      Array or tensor of shape `(len(homology_dims), 40)`, zero for a dimension
      without finite intervals. For a tensor it is differentiable, except the number
      of intervals.
    """
    table, selected = _split_table(ph, homology_dims)
    is_torch = _is_tensor(ph)
    torch_mod: Any = None
    if is_torch:
        import torch as torch_mod
    channels = []
    for dim in selected:
        of_dim = np.flatnonzero(_finite_dim_mask(table, dim))
        if of_dim.size == 0:
            if is_torch:
                births = _take(ph, table, of_dim, 1)
                # The empty sum keeps a tensor connected to `ph`.
                channels.append(
                    _constant(np.zeros(len(PERSISTENCE_STATISTICS)), births) + births.sum()
                )
            else:
                channels.append(np.zeros(len(PERSISTENCE_STATISTICS), dtype=np.float64))
        elif is_torch:
            births, deaths = _take(ph, table, of_dim, 1), _take(ph, table, of_dim, 2)
            channels.append(
                _statistics_torch(births, deaths, table[of_dim, 1], table[of_dim, 2], torch_mod)
            )
        else:
            channels.append(_statistics_numpy(table[of_dim, 1], table[of_dim, 2]))
    return _stack(channels, ph, dtype)


def euler_curve(
    arr: np.ndarray | "torch.Tensor",
    *,
    filtration: str = "V",
    periodic: bool | Sequence[bool] = False,
    value_range: tuple[float, float] | None = None,
    n_bins: int = 32,
    average: bool = True,
    n_threads: int = 0,
    dtype: Any | None = None,
) -> np.ndarray | "torch.Tensor":
    """Compute the Euler characteristic curve of an image, without its persistent homology.

    At the value `t` it is the Euler characteristic of the sublevel set at `t`, the
    alternating sum of the Betti curves of every dimension. It takes a small part of
    the time of `compute_ph`.

    Parameters
    - arr:
      Numeric or boolean array, or floating-point torch tensor, with 1 to 4 axes. For
      the superlevel sets, pass `-arr`.
    - filtration, periodic, n_threads:
      As in `compute_ph`.
    - value_range:
      The range `(min, max)` of values, divided into `n_bins` equal bins. Defaults to
      the smallest and largest finite value of `arr`; fix it for a dataset or a loss.
    - n_bins:
      Number of bins.
    - average:
      If `True` (default), the mean of the curve over each bin, which is differentiable
      with respect to the image. If `False`, the value at the center of each bin, an
      integer; it has no gradient.
    - dtype:
      Output dtype. Defaults to `float32` for an array, and to that of `arr` for a tensor.

    Returns
    - curve:
      Array or tensor of shape `(n_bins,)`.
    """
    construction = filtration.upper()
    if construction not in ("V", "T"):
        raise ValueError(f"filtration must be 'V' or 'T', got {filtration!r}")
    if _is_tensor(arr):
        if not arr.is_floating_point():
            raise TypeError(f"Expected floating point tensor, got dtype {arr.dtype}")
        from .torch_utils import _EulerCurveTorch, _image_on_cpu

        image = _image_on_cpu(arr)
    else:
        image = np.asarray(arr)
        if not (np.issubdtype(image.dtype, np.number) or image.dtype == np.bool_):
            raise TypeError("Expected a numeric or boolean numpy array")
        if image.dtype not in (np.float32, np.float64) or not image.flags.aligned:
            narrow = np.can_cast(image.dtype, np.float32, casting="safe")
            image = image.astype(np.float32 if narrow else np.float64)
    if image.ndim < 1 or image.ndim > 4:
        raise ValueError("Expected 1 to 4 axes")
    if value_range is None:
        low, high = _finite_extremes(image)
        value_range = _range_of(low, high)
    edges = _edges(value_range, n_bins)
    grid = edges if average else _centers(edges)
    options = dict(tconstruction=construction == "T", periodic=periodic, n_threads=n_threads)
    if not _is_tensor(arr):
        curve = eulerCurve(image, grid, average=average, **options)
        return curve.astype(np.float32 if dtype is None else dtype, copy=False)
    return _EulerCurveTorch.apply(
        arr if average else arr.detach(), image, grid, average, options,
        _resolve_torch_float_dtype(dtype, fallback=arr.dtype),
    )


def _directions(ndim: int, count: int) -> np.ndarray:
    """Unit vectors: evenly spaced in the plane, and close to that in space."""
    if ndim == 2:
        angles = 2 * np.pi * np.arange(count) / count
        return np.stack([np.cos(angles), np.sin(angles)], axis=1)
    # Points along a spiral that turns by the golden angle.
    height = 1 - (2 * np.arange(count) + 1) / count
    angles = np.pi * (1 + 5**0.5) * (np.arange(count) + 0.5)
    radius = np.sqrt(1 - height**2)
    return np.stack([radius * np.cos(angles), radius * np.sin(angles), height], axis=1)


def euler_transform(
    mask: np.ndarray,
    *,
    n_directions: int | None = None,
    n_bins: int = 32,
    rotation_invariant: bool = True,
    radius: float | None = None,
    filtration: str = "T",
    n_threads: int = 0,
    dtype: Any = np.float32,
) -> np.ndarray:
    """Describe the shape in a binary image or volume by Euler curves in many directions.

    For each direction, the curve is the Euler characteristic of the part of the shape
    below a line (a plane for a volume) that sweeps across it. This Euler
    characteristic transform tells apart shapes with the same Betti numbers. By default
    the position and the size of the shape do not matter, and its rotation matters little.
    Mirror images are then not told apart.

    Parameters
    - mask:
      Array with 2 or 3 axes, nonzero in the shape. Pass one shape at a time, with
      voxels of equal lengths along the axes.
    - n_directions:
      Number of directions. Defaults to 16 for an image and 32 for a volume.
    - n_bins:
      Number of bins of each curve, from `-radius` to `radius` around the centroid.
    - rotation_invariant:
      If `True` (default), combine the directions into features that would not change
      under a rotation if there were no pixels: for an image their mean and the absolute
      values of their discrete Fourier transform, and for a volume their mean and standard
      deviation. These are the same for a shape and its mirror image. If `False`, return
      the curve of each direction, which is better for shapes in a common orientation.
    - radius:
      Distance from the centroid that the bins cover, in pixels. Defaults to that of the
      farthest pixel of each shape, so the size does not matter. Give the same number
      for all shapes to tell sizes apart.
    - filtration, n_threads:
      As in `compute_ph`. With `"T"` (default) pixels that touch diagonally are connected.
    - dtype:
      Output dtype.

    Returns
    - transform:
      Array of shape `(n_directions // 2 + 1, n_bins)` for an image and `(2, n_bins)` for
      a volume, or `(n_directions, n_bins)` without `rotation_invariant`. It is zero for
      an empty mask.
    """
    shape = np.asarray(mask) != 0
    if shape.ndim not in (2, 3):
        raise ValueError("Expected a mask with 2 or 3 axes")
    if n_directions is None:
        n_directions = 16 if shape.ndim == 2 else 32
    if n_directions < 1:
        raise ValueError("`n_directions` must be >= 1.")
    if radius is not None and not 0 < radius < np.inf:
        raise ValueError("`radius` must be positive and finite.")
    if filtration.upper() not in ("V", "T"):
        raise ValueError(f"filtration must be 'V' or 'T', got {filtration!r}")
    _edges((-1.0, 1.0) if radius is None else (-radius, radius), n_bins)  # checks them
    curves = np.zeros((n_directions, n_bins))
    lines = [np.flatnonzero(shape.any(axis=tuple(a for a in range(shape.ndim) if a != axis)))
             for axis in range(shape.ndim)]
    if lines[0].size:
        shape = shape[tuple(slice(line[0], line[-1] + 1) for line in lines)]
        # Positions relative to the centroid, along each axis.
        axes = []
        for axis, length in enumerate(shape.shape):
            counts = shape.sum(axis=tuple(a for a in range(shape.ndim) if a != axis), dtype=np.float64)
            axes.append(np.arange(length) - np.arange(length) @ counts / counts.sum())
        if radius is None:
            radius = float(np.sqrt(sum(np.ix_(*(x**2 for x in axes)))[shape].max())) or 1.0
        outside = ~shape
        for curve, direction in zip(curves, _directions(shape.ndim, n_directions)):
            height = sum(np.ix_(*(x * step for x, step in zip(axes, direction))))
            height[outside] = np.inf
            curve[:] = euler_curve(
                height, filtration=filtration, value_range=(-radius, radius), n_bins=n_bins,
                n_threads=n_threads, dtype=np.float64)
    if rotation_invariant:
        if shape.ndim == 2:
            # The mean over the directions does not change either, and keeps its sign.
            mean = curves.mean(axis=0)
            curves = np.abs(np.fft.rfft(curves, axis=0, norm="forward"))
            curves[0] = mean
        else:
            curves = np.stack([curves.mean(axis=0), curves.std(axis=0)])
    return curves.astype(dtype, copy=False)


def _finite_extremes(image: np.ndarray) -> tuple[float, float]:
    if image.size == 0:
        raise ValueError("The image is empty.")
    low, high = float(image.min()), float(image.max())
    if not np.isfinite([low, high]).all():
        finite = image[np.isfinite(image)]
        if finite.size == 0:
            raise ValueError("The image has no finite value to estimate the range of its curve.")
        low, high = float(finite.min()), float(finite.max())
    return low, high


__all__ = [
    "PERSISTENCE_STATISTICS", "betti_curve", "euler_curve", "euler_transform", "fit_curves",
    "persistence_landscape", "persistence_statistics",
]
