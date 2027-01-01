# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""Lightweight plotting helpers for persistence diagrams, cycles and vectorizations.

This module intentionally avoids a dependency on `persim`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Iterable, Sequence

import numpy as np

from .curves import _centers, _edges
from .utils import (
    _inside_points,
    _is_tensor,
    _numpy_table,
    _with_infinities,
    select_pairs,
    to_gudhi_diagrams,
)
from .vectorization import _validate_resolved_ranges

if TYPE_CHECKING:
    import torch

    Table = np.ndarray | torch.Tensor


def _as_diagram_array(diagram: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
    arr = np.asarray(diagram, dtype=np.float64)
    if arr.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError("Each diagram must have shape (n, 2).")
    return arr


def _is_table(array: np.ndarray) -> bool:
    """Whether the columns are [dim, birth, death, ...] and not [birth, death]."""
    return array.ndim == 2 and array.shape[1] >= 3


def _normalize_diagrams(diagrams: Any) -> tuple[list[int], list[np.ndarray]]:
    """The homology dimension, or else the position, and the end points of each diagram."""
    if isinstance(diagrams, np.ndarray) or _is_tensor(diagrams):
        table = _numpy_table(diagrams)
        out = to_gudhi_diagrams(table) if _is_table(table) else [_as_diagram_array(table)]
        return list(range(len(out))), out
    dims, out = [], []
    for position, diagram in enumerate(diagrams):
        table = _numpy_table(diagram)
        if _is_table(table):
            found = np.unique(table[:, 0])
            if found.size > 1:
                raise ValueError("Each table in a list must hold one homology dimension.")
            dims.append(int(found[0]) if found.size else position)
            out.append(table[:, 1:3])
        else:
            dims.append(position)
            out.append(_as_diagram_array(table))
    return dims, out


class _Frame:
    """The range of a diagram, and the lines on which infinite values are drawn."""

    def __init__(self, diagrams: Sequence[np.ndarray],
                 value_range: tuple[float, float] | None) -> None:
        ends = np.concatenate([np.empty((0, 2)), *diagrams])
        if value_range is None:
            finite = ends[np.isfinite(ends)]
            low, high = (finite.min(), finite.max()) if finite.size else (0.0, 1.0)
        else:
            low, high = value_range
            if not (np.isfinite([low, high, high - low]).all() and low < high):
                raise ValueError("`value_range` must be finite and satisfy min < max.")
        self.low, self.high = float(low), float(high)
        span = self.high - self.low
        if span <= 1e-13 * max(abs(self.low), abs(self.high)):  # equal up to rounding
            span = abs(self.high) or 1.0
        self.pad = 0.08 * span
        self.inf_y = self.high + 0.15 * span
        self.minus_inf_x = self.low - 0.15 * span
        self.has_inf = bool(np.any(ends[:, 1] == np.inf))
        self.has_minus_inf = bool(np.any(ends[:, 0] == -np.inf))

    def place(self, ends: np.ndarray) -> np.ndarray:
        births = np.where(ends[:, 0] == -np.inf, self.minus_inf_x, ends[:, 0])
        deaths = np.where(ends[:, 1] == np.inf, self.inf_y, ends[:, 1])
        return np.stack([births, deaths], axis=1)


def plot_diagrams(
    diagrams: "Table | Iterable[Table | Sequence[Sequence[float]]]",
    *,
    labels: Sequence[str] | None = None,
    value_range: tuple[float, float] | None = None,
    ax=None,
    title: str | None = None,
    legend: bool = True,
    diagonal: bool = True,
    marker_size: float = 18.0,
    alpha: float = 0.8,
    show: bool = False,
):
    """Plot one or more persistence diagrams.

    Parameters
    - diagrams: a PH table with columns `[dim, birth, death, ...]`, a single (n, 2)
      array of births and deaths, or a list of such arrays, for example from
      `group_by_dim` or `to_gudhi_diagrams`. Torch tensors are accepted too.
    - labels: labels for the legend, one for each diagram. For a table, one for each
      dimension from 0, or only for those that occur. Default: `H0`, `H1`, ...
    - value_range: common `(min, max)` of the births and deaths to show, for comparing
      several plots. Defaults to the range of the finite values.
    - ax: optional matplotlib axis.
    - title: optional axis title.
    - diagonal: whether to draw y=x.
    - legend: whether to show legend.

    Each homology dimension always has the same color. Deaths at infinity are drawn on
    a line above the others, and births at minus infinity, such as those in the frame
    added by ``embedded=True``, on a line left of the others. DBL_MAX and -DBL_MAX count
    as infinite, and an interval from minus infinity to minus infinity is not drawn.

    Returns the Matplotlib axis.
    """
    import matplotlib.pyplot as plt

    dims, diag_list = _normalize_diagrams(diagrams)
    diag_list = [d[d[:, 1] != -np.inf] for d in map(_with_infinities, diag_list)]
    if labels is None:
        labels = [f"H{dim}" for dim in dims]
    elif len(labels) != len(dims):
        present = [i for i, d in enumerate(diag_list) if len(d)]
        if len(labels) != len(present):
            raise ValueError("labels length must match number of diagrams")
        dims, diag_list = [dims[i] for i in present], [diag_list[i] for i in present]
    # Diagrams of the same dimension, such as those of two images, need different colors.
    colors = dims if len(set(dims)) == len(dims) else range(len(dims))

    frame = _Frame(diag_list, value_range)
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))
    lo, hi, pad = frame.low, frame.high, frame.pad
    left = frame.minus_inf_x - pad if frame.has_minus_inf else lo - pad
    upper = frame.inf_y + pad if frame.has_inf else hi + pad

    for label, color, d in zip(labels, colors, diag_list):
        if len(d):
            ax.scatter(*frame.place(d).T, s=marker_size, alpha=alpha, label=label, color=f"C{color}")

    if diagonal:
        ax.plot([lo - pad, upper], [lo - pad, upper], "k--", linewidth=1.0, alpha=0.6)

    if frame.has_inf:
        ax.axhline(frame.inf_y, color="gray", linestyle=":", linewidth=1.0, alpha=0.7)
        ax.text(
            left + pad * 0.3,
            frame.inf_y,
            "inf",
            va="bottom",
            ha="left",
            fontsize=9,
            color="gray",
        )

    if frame.has_minus_inf:
        ax.axvline(frame.minus_inf_x, color="gray", linestyle=":", linewidth=1.0, alpha=0.7)
        ax.text(frame.minus_inf_x, lo - pad * 0.7, "-inf", va="bottom", ha="left", fontsize=9, color="gray")

    ax.set_xlabel("Birth")
    ax.set_ylabel("Death")
    ax.set_xlim(left, hi + pad)
    ax.set_ylim(lo - pad, upper)
    ax.grid(True, alpha=0.2)
    if title is not None:
        ax.set_title(title)
    if legend is True and any(map(len, diag_list)):
        ax.legend(loc="lower right")
    if show:
        plt.show()
    return ax


def plot_features(
    image: np.ndarray | Sequence[Any],
    ph: "Table",
    *,
    top: int | None = 10,
    cycles: Sequence[Sequence[Sequence[int]] | np.ndarray] | None = None,
    filtration: str = "V",
    embedded: bool = False,
    periodic: bool | Sequence[bool] = False,
    axes=None,
    cmap: str = "gray",
    title: str | None = None,
    show: bool = False,
):
    """Show where the most persistent features of an image are, beside its diagram.

    The longest intervals get the same number in both plots, 1 for the longest. In the
    image a number stands at a pixel in the feature: the creator of a component, and the
    destroyer of a hole, which is its extreme pixel. Infinite intervals come first.

    Parameters
    - image: the image, with two axes, or a signal with one. It need not be the array
      that was given to `compute_ph`, for example if that was its negative.
    - ph: its PH table, an array or a torch tensor. `select_pairs` can choose some
      intervals first.
    - top: how many of the intervals to number; `None` for all.
    - cycles: the cycles of ``compute_ph(..., representatives=True)``, one for each row
      of `ph`, to draw those of the numbered loops. Where a new edge splits a hole in
      two, the cycle can go around the other part, without the numbered pixel.
    - filtration, embedded, periodic: the options given to `compute_ph`, which decide
      where the cycles lie on the pixels.
    - axes: two Matplotlib axes, for the image and for the diagram.
    - cmap: color map of the image.
    - title: title of the image.

    Returns the two axes.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patheffects import withStroke

    array = np.asarray(image)
    if array.ndim not in (1, 2) or array.size == 0:
        raise ValueError("image must be a nonempty array with one or two axes.")
    table = _numpy_table(ph)
    if not _is_table(table):
        raise ValueError("Expected a PH table of shape (n, >=3)")
    if cycles is not None and len(cycles) != len(table):
        raise ValueError("`cycles` must have one entry for each row of `ph`.")
    drawn = np.flatnonzero(_with_infinities(table[:, 1:3])[:, 1] != -np.inf)
    selected, rows = select_pairs(
        table[drawn], top=len(drawn) if top is None else top, return_index=True)
    points = _inside_points(selected, array.shape)
    if axes is None:
        _, axes = plt.subplots(1, 2, figsize=(11, 5))
    on_image, on_diagram = axes
    outline = [withStroke(linewidth=2.5, foreground="white")]

    def number(ax, at, rank, color):
        ax.annotate(str(rank), at, xytext=(4, 4), textcoords="offset points", color=color,
                    fontsize=10, fontweight="bold", path_effects=outline, annotation_clip=True)

    if array.ndim == 1:
        on_image.plot(array, color="0.4", linewidth=1.0)
        on_image.set_xlabel("Position")
    else:
        on_image.imshow(array, cmap=cmap, interpolation="nearest")
        if cycles is not None:
            loops = np.flatnonzero(selected[:, 0] == 1)
            plot_cycles(
                [cycles[drawn[rows[i]]] for i in loops], image=array, overlay=False,
                filtration=filtration, embedded=embedded, periodic=periodic, ax=on_image,
                colors=["C1"] * len(loops), linewidth=1.5)
            on_image.set_xlabel("")
            on_image.set_ylabel("")
    if title is not None:
        on_image.set_title(title)

    plot_diagrams(table, ax=on_diagram, alpha=0.35)
    ends = _with_infinities(table[drawn, 1:3])
    places = _Frame([ends], None).place(ends)[rows]
    for i, dim in enumerate(selected[:, 0].astype(int)):
        color = f"C{dim}"
        number(on_diagram, places[i], i + 1, color)
        if points[i, 0] >= 0:
            at = (points[i, 0], array[points[i, 0]]) if array.ndim == 1 else points[i, ::-1]
            on_image.plot(*at, "o", color=color, markeredgecolor="white", markersize=6)
            number(on_image, at, i + 1, color)
    if show:
        plt.show()
    return on_image, on_diagram


def plot_barcode(
    ph: "Table",
    *,
    ax=None,
    title: str | None = None,
    xlabel: str = "Filtration value",
    linewidth: float | None = None,
    legend: bool = True,
    show: bool = False,
):
    """Plot the intervals of a PH table as horizontal bars.

    The bars are ordered by dimension and by birth, from the bottom. An infinite end is
    drawn as an arrow at the border of the plot, and an interval of length 0, such as a
    feature in a single frame of `compute_zigzag`, as a dot. An interval from minus
    infinity to minus infinity is not drawn. `select_pairs` can choose
    the longest intervals of a large table.

    Parameters
    - ph: table with columns `[dim, birth, death, ...]`, an array or a torch tensor.
    - ax: optional matplotlib axis.
    - linewidth: width of the bars; by default it depends on their number.

    Returns the Matplotlib axis.
    """
    import matplotlib.pyplot as plt

    table = _numpy_table(ph)
    if not _is_table(table):
        raise ValueError("Expected a PH table of shape (n, >=3)")
    ends = _with_infinities(table[:, 1:3])
    drawn = ends[:, 1] != -np.inf
    dims, ends = table[drawn, 0].astype(int), ends[drawn]
    order = np.lexsort((ends[:, 1], ends[:, 0], dims))
    dims, ends = dims[order], ends[order]
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    frame = _Frame([ends], None)
    left, right = frame.low - frame.pad, frame.high + frame.pad
    births, deaths = np.clip(ends, left, right).T
    if linewidth is None:
        linewidth = float(np.clip(150 / max(len(ends), 1), 0.8, 6.0))
    height = np.arange(len(ends))
    for dim in np.unique(dims):
        rows, color = dims == dim, f"C{dim}"
        ax.hlines(height[rows], births[rows], deaths[rows], color=color, linewidth=linewidth,
                  label=f"H{dim}")
        for marker, at, x in ((".", rows & (births == deaths), births),
                              (">", rows & (ends[:, 1] == np.inf), deaths),
                              ("<", rows & (ends[:, 0] == -np.inf), births)):
            if at.any():  # an empty line without clipping would upset the layout of a figure
                ax.plot(x[at], height[at], marker, color=color, clip_on=False)
    ax.set_xlim(left, right)
    ax.set_ylim(-1, max(len(ends), 1))
    ax.set_yticks([])
    ax.set_xlabel(xlabel)
    if title is not None:
        ax.set_title(title)
    if legend and len(ends):
        ax.legend(loc="upper left")  # the last bars start late
    if show:
        plt.show()
    return ax


def _to_numpy(values: Any) -> np.ndarray:
    return _numpy_table(values) if _is_tensor(values) else np.asarray(values)


def plot_curves(
    curves: "Table",
    *,
    value_range: tuple[float, float],
    homology_dims: Sequence[int] | None = None,
    labels: Sequence[str] | None = None,
    ax=None,
    title: str | None = None,
    legend: bool = True,
    show: bool = False,
):
    """Plot Betti curves, persistence landscapes or Euler curves over the filtration values.

    Each number is drawn at the center of its bin. With the settings of `fit_curves`:

    >>> cripser.plot_curves(cripser.betti_curve(ph, **settings), **settings)

    Parameters
    - curves: the output of `betti_curve`, `persistence_landscape` (fainter lines for the
      later layers) or `euler_curve`, or several curves of shape `(n_curves, n_bins)`.
    - value_range: the range given to that function.
    - homology_dims: the dimensions given to it, for the colors and the legend.
    - labels: labels for the legend instead.
    - ax: optional matplotlib axis.

    Returns the Matplotlib axis.
    """
    import matplotlib.pyplot as plt

    values = _to_numpy(curves)
    if values.ndim not in (1, 2, 3):
        raise ValueError("`curves` must have one to three axes.")
    if values.ndim < 3:  # one layer
        values = np.atleast_2d(values)[:, None]
    dims = range(len(values)) if homology_dims is None else [int(dim) for dim in homology_dims]
    if labels is None and homology_dims is not None:
        labels = [f"H{dim}" for dim in dims]
    if len(dims) != len(values) or (labels is not None and len(labels) != len(values)):
        raise ValueError("Give one homology dimension or label for each curve.")
    centers = _centers(_edges(value_range, values.shape[2]))
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))
    for i, layers in enumerate(values):
        for k, layer in enumerate(layers):
            ax.plot(centers, layer, color=f"C{dims[i]}", alpha=0.75**k,
                    label=labels[i] if labels is not None and k == 0 else None)
    ax.set_xlim(*value_range)
    ax.set_xlabel("Filtration value")
    if title is not None:
        ax.set_title(title)
    if legend and labels is not None:
        ax.legend(loc="best")
    if show:
        plt.show()
    return ax


def plot_persistence_image(
    image: "Table",
    *,
    birth_range: tuple[float, float],
    life_range: tuple[float, float],
    homology_dims: Sequence[int] | None = None,
    sigma: float | None = None,
    axes=None,
    cmap: str = "magma",
    colorbar: bool = True,
    show: bool = False,
):
    """Plot a persistence image, one panel for each homology dimension.

    The panels share their color scale. With the settings of `fit_persistence_image`:

    >>> image = cripser.persistence_image(ph, **settings)
    >>> cripser.plot_persistence_image(image, **settings)

    Parameters
    - image: the output of `persistence_image`, or one of its channels.
    - birth_range, life_range: the ranges given to that function. Its values belong to
      points from one end of a range to the other, which become the pixel centers.
    - homology_dims: the dimensions given to it, for the titles.
    - sigma: ignored, so that the settings can be passed as they are.
    - axes: Matplotlib axes, one for each dimension.

    Returns the array of axes.
    """
    import matplotlib.pyplot as plt

    channels = _to_numpy(image)
    if channels.ndim == 2:
        channels = channels[None]
    if channels.ndim != 3 or channels.size == 0:
        raise ValueError("`image` must have shape (dimensions, lifetimes, births).")
    _validate_resolved_ranges(*birth_range, *life_range, name="Persistence-image")
    if homology_dims is not None and len(homology_dims) != len(channels):
        raise ValueError("Give one homology dimension for each channel.")
    if axes is None:
        _, axes = plt.subplots(1, len(channels), figsize=(4.2 * len(channels), 3.6), squeeze=False,
                               layout="constrained")
    axes = np.atleast_1d(np.asarray(axes, dtype=object)).reshape(-1)
    if len(axes) != len(channels):
        raise ValueError("Give one axis for each homology dimension.")

    def borders(limits, count):
        half = 0.5 * (limits[1] - limits[0]) / max(count - 1, 1)
        return limits[0] - half, (limits[1] if count > 1 else limits[0]) + half

    extent = (*borders(birth_range, channels.shape[2]), *borders(life_range, channels.shape[1]))
    top = float(channels.max()) or 1.0
    for i, (ax, channel) in enumerate(zip(axes, channels)):
        shown = ax.imshow(channel, origin="lower", extent=extent, aspect="auto", cmap=cmap,
                          vmin=0.0, vmax=top)
        ax.set_xlabel("Birth")
        ax.set_ylabel("Lifetime")
        if homology_dims is not None:
            ax.set_title(f"H{homology_dims[i]}")
    if colorbar:
        axes[0].figure.colorbar(shown, ax=list(axes))
    if show:
        plt.show()
    return axes


def _as_planar_h1_cycle(cycle: Sequence[Sequence[int | float]] | np.ndarray) -> np.ndarray:
    """Validate the compact H_1 cell encoding returned by ``compute_ph``."""
    cells = np.asarray(cycle)
    if cells.ndim != 2 or cells.shape[1] != 4:
        raise ValueError(
            "A 2-D H_1 cycle must have shape (n, 4): [x, y, z, cell_type]."
        )
    if cells.shape[0] == 0:
        raise ValueError("A cycle must contain at least one cell.")
    if not np.all(np.isfinite(cells)) or not np.all(cells == np.floor(cells)):
        raise ValueError("Cycle cells must use finite integer coordinates and cell types.")

    cells = cells.astype(np.int64, copy=False)
    if np.any(cells[:, 2] != 0):
        raise ValueError("Only planar H_1 cycles (z == 0) can be drawn on a 2-D image.")
    if np.any((cells[:, 3] != 0) & (cells[:, 3] != 1)):
        raise ValueError("Planar H_1 cycles may contain only x-edges (0) and y-edges (1).")
    if len(cells) == 1:
        raise ValueError("A single cell is not a loop: select the cycles of the H1 intervals.")
    return cells


def _cycle_line(
    cells: np.ndarray,
    offset: Sequence[float] = (0.0, 0.0),
    periods: Sequence[int] = (0, 0),
) -> np.ndarray:
    """The points ``[y, x]`` of a line for ``imshow``, whose pixel centers are integers.

    A row of NaN separates the edges: one line is much faster to draw than many.
    ``offset`` is the grid position of the center of pixel ``(0, 0)``. A positive
    period of an axis draws the edges again at the opposite border.
    """
    starts = cells[:, :2] - np.asarray(offset, dtype=np.float64)
    ends = starts.copy()
    ends[np.arange(len(cells)), cells[:, 3]] += 1
    segments = np.stack([starts, ends], axis=1)
    for axis, period in enumerate(periods):
        if period:
            copies = [segments]
            for shift in (-period, period):
                moved = segments[:, :, axis] + shift
                middle = moved.mean(1)  # an edge that only ends at the border is outside
                seen = (middle >= -0.5) & (middle <= period - 0.5)
                copy = segments[seen].copy()
                copy[:, :, axis] = moved[seen]
                copies.append(copy)
            segments = np.concatenate(copies)
    breaks = np.full((len(segments), 1, 2), np.nan)
    return np.concatenate([segments[:, :, ::-1], breaks], axis=1).reshape(-1, 2)


def _cycle_layout(filtration, embedded, periodic, image):
    """The arguments of ``_cycle_line`` for the options of ``compute_ph``."""
    if filtration.upper() not in ("V", "T"):
        raise ValueError(f"filtration must be 'V' or 'T', got {filtration!r}")
    periodic = (periodic,) * 2 if np.ndim(periodic) == 0 else tuple(periodic)
    if len(periodic) != 2:
        raise ValueError("periodic must be a boolean, or one for each axis of the image.")
    # Vertices are pixel centers in V and pixel corners in T; embedding pads the other axes.
    corner = 0.5 if filtration.upper() == "T" else 0.0
    offset = [corner + (1.0 if embedded and not wraps else 0.0) for wraps in periodic]
    if image is None:
        return offset, (0, 0)
    if np.ndim(image) != 2:
        raise ValueError("image must be a two-dimensional array.")
    if np.size(image) == 0:
        raise ValueError("image must not be empty.")
    return offset, [n if wraps else 0 for n, wraps in zip(np.shape(image), periodic)]


def plot_cycle(
    cycle: Sequence[Sequence[int | float]] | np.ndarray,
    *,
    image: np.ndarray | Sequence[Sequence[float]] | None = None,
    overlay: bool = True,
    filtration: str = "V",
    embedded: bool = False,
    periodic: bool | Sequence[bool] = False,
    ax=None,
    color: str = "tab:red",
    linewidth: float = 2.5,
    alpha: float = 1.0,
    label: str | None = None,
    image_cmap: str = "gray",
    image_alpha: float = 0.85,
    interpolation: str = "nearest",
    show: bool = False,
):
    """Plot one planar H₁ representative cycle.

    ``cycle`` uses the compact cell encoding returned by
    ``compute_ph(..., representatives=True)``: each row is
    ``[x, y, z, cell_type]``.  In 2-D, cell type ``0`` is an x-edge and ``1``
    is a y-edge.

    Pixels lie as in Matplotlib's ``imshow``: ``x``, the first axis of the array,
    runs down, and ``y`` to the right. So ``image`` appears as with ``imshow``, and
    a cycle can be drawn on an ``ax`` that already shows the image. Give the
    ``filtration``, ``embedded`` and ``periodic`` options of ``compute_ph``: they
    decide where the cells lie on the pixels. With ``periodic`` and ``image``,
    edges at a seam appear at both borders. With ``embedded``, the plot extends to
    cells in the padding. ``overlay=False`` does not draw ``image``.

    The function returns the Matplotlib axis, making repeated calls with the
    same ``ax`` convenient for comparing or layering cycles.
    """
    return plot_cycles(
        [cycle], image=image, overlay=overlay, filtration=filtration, embedded=embedded,
        periodic=periodic, ax=ax, colors=[color], labels=None if label is None else [label],
        linewidth=linewidth, alpha=alpha, image_cmap=image_cmap, image_alpha=image_alpha,
        interpolation=interpolation, show=show,
    )


def plot_cycles(
    cycles: Iterable[Sequence[Sequence[int | float]] | np.ndarray],
    *,
    image: np.ndarray | Sequence[Sequence[float]] | None = None,
    overlay: bool = True,
    filtration: str = "V",
    embedded: bool = False,
    periodic: bool | Sequence[bool] = False,
    ax=None,
    colors: Sequence[str] | None = None,
    labels: Sequence[str] | None = None,
    linewidth: float = 2.5,
    alpha: float = 1.0,
    image_cmap: str = "gray",
    image_alpha: float = 0.85,
    interpolation: str = "nearest",
    show: bool = False,
):
    """Plot multiple planar H₁ representative cycles, optionally over an image.

    The options are those of :func:`plot_cycle`.
    """
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    cells = [_as_planar_h1_cycle(cycle) for cycle in cycles]
    if colors is not None and len(colors) != len(cells):
        raise ValueError("colors length must match the number of cycles.")
    if labels is not None and len(labels) != len(cells):
        raise ValueError("labels length must match the number of cycles.")
    offset, periods = _cycle_layout(filtration, embedded, periodic, image)
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))

    if image is not None and overlay:
        ax.imshow(np.asarray(image), cmap=image_cmap, alpha=image_alpha,
                  interpolation=interpolation, origin="upper")
    on_image = bool(ax.images)
    default_colors = plt.get_cmap("tab10")
    lines = [_cycle_line(cycle, offset, periods) for cycle in cells]
    for index, line in enumerate(lines):
        ax.add_collection(
            LineCollection(
                [line],
                colors=[colors[index] if colors is not None else default_colors(index % 10)],
                linewidths=linewidth,
                alpha=alpha,
                label=labels[index] if labels is not None else None,
            ),
            autolim=not on_image,
        )
    if not on_image:
        ax.autoscale_view()
        if not ax.yaxis_inverted():
            ax.invert_yaxis()
    elif embedded and lines:
        # Loops around features at the border pass through the padding, outside the image.
        points = np.concatenate(lines)
        first, last = np.nanmin(points, axis=0), np.nanmax(points, axis=0)
        for axis, limits, set_limits in ((0, ax.get_xlim(), ax.set_xlim), (1, ax.get_ylim(), ax.set_ylim)):
            if offset[1 - axis] < 1:  # periodic, so not padded
                continue
            low, high = sorted(limits)
            low = first[axis] - 0.5 if first[axis] < low else low
            high = last[axis] + 0.5 if last[axis] > high else high
            set_limits((low, high) if limits[0] < limits[1] else (high, low))
    ax.set_aspect("equal")
    ax.set_xlabel("y")
    ax.set_ylabel("x")
    if labels is not None and cells:
        ax.legend(loc="best")
    if show:
        plt.show()
    return ax
