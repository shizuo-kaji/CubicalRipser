# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""Curves and summary statistics of persistence diagrams, and of images directly.

Every function takes NumPy arrays or torch tensors and returns the same kind. With a
tensor the result is differentiable, so it can be part of a loss.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Iterable, Sequence

import numpy as np

from ._cripser import eulerCurve  # type: ignore
from .utils import _INF_CUTOFF, _is_tensor, _numpy_table
from .vectorization import (
    _default_dims_from_numpy,
    _parse_numpy_table,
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
    """The table without its gradient, the homology dimensions, and the rows of each."""
    table = _numpy_table(ph)
    dims_raw, dims, _, _, finite = _parse_numpy_table(table)
    selected = _validate_homology_dims(
        homology_dims, default_dims=_default_dims_from_numpy(dims_raw)
    )
    usable = np.isfinite(dims_raw) & ~np.isnan(table[:, 1]) & ~np.isnan(table[:, 2])
    return table, selected, [usable & (dims == dim) for dim in selected], finite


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


def _curve_range(table: np.ndarray, rows: np.ndarray) -> tuple[float, float] | None:
    """The smallest and the largest finite birth or death."""
    ends = table[rows, 1:3]
    ends = ends[np.abs(ends) < _INF_CUTOFF]
    return (float(ends.min()), float(ends.max())) if ends.size else None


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


def _table_edges(table, rows, value_range, n_bins: int) -> np.ndarray:
    if value_range is None:
        value_range = _curve_range(table, np.any(rows, axis=0))
        if value_range is None:
            raise ValueError("No finite PH pairs available to estimate the range of a curve.")
        value_range = _range_of(*value_range)
    return _edges(value_range, n_bins)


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
    ranges = []
    for ph in diagrams:
        table, dims, rows, _ = _split_table(ph, selected)
        found.update(dim for dim, mask in zip(dims, rows) if mask.any())
        limits = _curve_range(table, np.any(rows, axis=0))
        if limits is not None:
            ranges.append(limits)
    if not ranges:
        raise ValueError("No finite PH pairs available to estimate the range of a curve.")
    return {
        "homology_dims": tuple(sorted(found)) if selected is None else selected,
        "value_range": _range_of(min(low for low, _ in ranges), max(high for _, high in ranges)),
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
    table, _, rows, _ = _split_table(ph, homology_dims)
    edges = _table_edges(table, rows, value_range, n_bins)
    centers = _centers(edges)
    channels = []
    for mask in rows:
        of_dim = np.flatnonzero(mask)
        level = np.zeros(n_bins, dtype=np.int64)
        partial = []
        for column, sign in ((1, 1), (2, -1)):
            ends = table[of_dim, column]
            # An endpoint counts in full from bin `first` on, and in part in the one before.
            if average:
                first = np.searchsorted(edges, ends, side="right")
                inside = (first > 0) & (first <= n_bins)
                partial.append((sign, of_dim[inside], column, first[inside]))
            else:
                first = np.searchsorted(centers, ends, side="left")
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
    if n_layers < 1:
        raise ValueError("`n_layers` must be >= 1.")
    table, _, rows, finite = _split_table(ph, homology_dims)
    edges = _table_edges(table, rows, value_range, n_bins)
    centers = _centers(edges)
    channels = []
    for mask in rows:
        of_dim = np.flatnonzero(mask & finite)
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


def _statistics(births, deaths, births_np: np.ndarray, deaths_np: np.ndarray, lib: Any):
    """The statistics of one dimension; the last two arguments are the values as arrays."""
    count = births_np.size

    def quantities(b, d, stack):
        return stack([b, d, 0.5 * (b + d), d - b])

    # Which intervals the quantiles lie between needs no gradient.
    values_np = quantities(births_np, deaths_np, np.stack)
    position = _LEVELS * (count - 1)
    low = np.floor(position).astype(np.int64)
    high = np.minimum(low + 1, count - 1)
    kth = np.unique(np.concatenate([low, high]))
    ranked = np.argpartition(values_np, kth, axis=1)
    span = np.diff(np.take_along_axis(values_np, ranked[:, [0, -1]], axis=1))
    varied = _constant((span[:, 0] > 0).astype(np.float64), births)
    span = _constant(np.where(span > 0, span, 1.0), births)

    values = quantities(births, deaths, lib.stack)
    flat = values.reshape(-1)
    offset = count * np.arange(4)[:, None]

    def at(ranks):
        index = ranked[:, ranks] + offset
        return flat[index if lib is np else lib.from_numpy(index).to(device=births.device)]

    lower = at(low)
    least, p10, p25, median, p75, p90, most = (
        lower + _constant(position - low, births) * (at(high) - lower)
    ).T
    mean = values.mean(1)
    # The square root has no derivative at 0, for equal values. In units of the
    # span the squares neither underflow nor overflow.
    squares = ((values - mean[:, None]) / span) ** 2
    std = varied * span[:, 0] * lib.sqrt(squares.mean(1) + (1.0 - varied))
    summary = lib.stack(
        [mean, std, median, p75 - p25, most - least, p10, p25, p75, p90]).T.reshape(-1)

    # A share this small adds nothing, and could become 0, without a logarithm.
    positive = np.flatnonzero(values_np[3] > 1e-30 * values_np[3].sum())
    if positive.size < count:
        lifetimes = values[3][positive if lib is np else lib.from_numpy(positive).to(births.device)]
    else:
        lifetimes = values[3]
    shares = lifetimes / lifetimes.sum()
    entropy = -(shares * lib.log(shares)).sum()
    number = _constant(np.array(float(count)), births)
    return lib.hstack([summary, lib.stack([number, entropy, most[3], values[3].sum()])])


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
    table, _, rows, finite = _split_table(ph, homology_dims)
    lib: Any = np
    if _is_tensor(ph):
        import torch as lib
    channels = []
    for mask in rows:
        of_dim = np.flatnonzero(mask & finite)
        births, deaths = _take(ph, table, of_dim, 1), _take(ph, table, of_dim, 2)
        if of_dim.size == 0:
            # The empty sum keeps a tensor connected to `ph`.
            channels.append(
                _constant(np.zeros(len(PERSISTENCE_STATISTICS)), births) + births.sum())
        else:
            channels.append(
                _statistics(births, deaths, table[of_dim, 1], table[of_dim, 2], lib))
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
