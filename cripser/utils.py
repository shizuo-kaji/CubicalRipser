# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""
Utilities for CubicalRipser's pybind modules under `cripser.utils`.

This submodule provides helpers to:
- Compute persistent homology via `cripser` or `tcripser`.
- Convert the returned array (n, 9) (or (n,11) for 4D) into GUDHI-compatible representations.

Columns of `computePH` output:
    [dim, birth, death, b_x, b_y, b_z, d_x, d_y, d_z]

GUDHI-compatible formats supported here:
- diagrams: List[np.ndarray] of shape (k_i, 2) per homology dimension i.
- persistence: List[Tuple[int, Tuple[float, float]]]

Infinite deaths (encoded internally as DBL_MAX) are converted to numpy.inf.
"""

from __future__ import annotations

import operator
import os
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, Iterable, List, Literal, Sequence, Sized, Tuple, Union, overload
from itertools import product

import numpy as np
from ._cripser import bettiNumbers, computePH, computePH_T, __version__  # type: ignore

if TYPE_CHECKING:
    import torch

ArrayLike = Union[np.ndarray, Sequence[float], Sequence[Sequence[float]]]


_INF_CUTOFF = np.finfo(np.float64).max / 2.0  # heuristic to detect DBL_MAX


def _with_infinities(values: np.ndarray) -> np.ndarray:
    """A copy with DBL_MAX and -DBL_MAX, which the core writes, as infinite values."""
    out = values.copy()
    infinite = np.flatnonzero(np.abs(values) >= _INF_CUTOFF)
    if infinite.size:
        out.flat[infinite] = np.copysign(np.inf, values.flat[infinite])
    return out


def _infinite_from(table: "np.ndarray | torch.Tensor") -> float:
    """The size from which a value of the table counts as infinite."""
    return _INF_CUTOFF if str(table.dtype).endswith("float64") else np.inf


def _is_tensor(value: Any) -> bool:
    # A tensor's defining module is loaded before the tensor can reach us.
    return isinstance(value, getattr(sys.modules.get("torch"), "Tensor", ()))


def _numpy_table(ph: "np.ndarray | Sequence[Sequence[float]] | torch.Tensor") -> np.ndarray:
    """The values of a PH table, without its gradient."""
    if _is_tensor(ph):
        if not ph.is_floating_point():
            raise TypeError(f"Expected floating-point PH tensor, got dtype {ph.dtype}.")
        ph = ph.detach().cpu().double().numpy()
    return np.asarray(ph, dtype=np.float64)


def _rows(ph: "np.ndarray | torch.Tensor", index: np.ndarray) -> "np.ndarray | torch.Tensor":
    """The rows of a table at integer positions, with their gradient for a tensor."""
    if not _is_tensor(ph):
        return ph[index]
    import torch

    return ph[torch.from_numpy(index).to(device=ph.device)]


def dual_embedding(arr: ArrayLike) -> np.ndarray:
    """Embed values onto the dual grid by taking local minima.

    Given an input array ``arr`` of shape ``(n1, ..., nd)``, return an array
    of shape ``(n1+1, ..., nd+1)`` where each output entry is the minimum of
    incident input cells (boundary handled naturally with fewer incidents).

    """
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim < 1 or a.ndim > 4:
        raise ValueError("dual_embedding expects a 1D-4D array")

    out_shape = tuple(s + 1 for s in a.shape)
    out = np.full(out_shape, np.inf, dtype=np.float64)

    # Each input cell contributes to one of the 2^d corners in the dual grid.
    for offset in product((0, 1), repeat=a.ndim):
        out_slice = tuple(slice(o, o + s) for o, s in zip(offset, a.shape))
        out[out_slice] = np.minimum(out[out_slice], a)

    return out


# The dtypes that computePH reads without a conversion, besides float64.
_DIRECT_DTYPES = tuple(map(np.dtype, (np.float32, np.uint8, np.int16, np.uint16, np.int32)))


@overload
def compute_ph(
    arr: np.ndarray,
    *,
    filtration: str = "V",
    maxdim: int = 3,
    top_dim: bool = False,
    embedded: bool = False,
    periodic: bool | Sequence[bool] = False,
    location: str = "yes",
    representatives: Literal[False] = False,
    n_threads: int = 0,
    threshold: float | None = None,
    inf_cutoff: bool = True,
    critical: bool = True,
    coeff: int = 2,
) -> np.ndarray: ...


@overload
def compute_ph(
    arr: np.ndarray,
    *,
    filtration: str = "V",
    maxdim: int = 3,
    top_dim: bool = False,
    embedded: bool = False,
    periodic: bool | Sequence[bool] = False,
    location: str = "yes",
    representatives: Literal[True],
    n_threads: int = 0,
    threshold: float | None = None,
    inf_cutoff: bool = True,
    critical: bool = True,
    coeff: int = 2,
) -> tuple[np.ndarray, list[list[list[int]]]]: ...


@overload
def compute_ph(
    arr: np.ndarray,
    *,
    filtration: str = "V",
    maxdim: int = 3,
    top_dim: bool = False,
    embedded: bool = False,
    periodic: bool | Sequence[bool] = False,
    location: str = "yes",
    representatives: Literal["array"],
    n_threads: int = 0,
    threshold: float | None = None,
    inf_cutoff: bool = True,
    critical: bool = True,
    coeff: int = 2,
) -> tuple[np.ndarray, list[np.ndarray]]: ...


@overload
def compute_ph(
    arr: np.ndarray,
    *,
    filtration: str = "V",
    maxdim: int = 3,
    top_dim: bool = False,
    embedded: bool = False,
    periodic: bool | Sequence[bool] = False,
    location: str = "yes",
    representatives: bool | Literal["array"] = False,
    n_threads: int = 0,
    threshold: float | None = None,
    inf_cutoff: bool = True,
    critical: bool = True,
    coeff: int = 2,
) -> np.ndarray | tuple[np.ndarray, list[list[list[int]]]] | tuple[np.ndarray, list[np.ndarray]]: ...


def compute_ph(
    arr: np.ndarray,
    *,
    filtration: str = "V",
    maxdim: int = 3,
    top_dim: bool = False,
    embedded: bool = False,
    periodic: bool | Sequence[bool] = False,
    location: str = "yes",
    representatives: bool | Literal["array"] = False,
    n_threads: int = 0,
    threshold: float | None = None,
    inf_cutoff: bool = True,
    critical: bool = True,
    coeff: int = 2,
) -> np.ndarray | tuple[np.ndarray, list[list[list[int]]]] | tuple[np.ndarray, list[np.ndarray]]:
    """Compute persistent homology using `cripser` or `tcripser`.

    Parameters
    - arr: numeric or boolean numpy array (1D/2D/3D/4D); contiguous arrays of float64, float32, uint8, int16, uint16 and int32 are read directly
    - maxdim, top_dim, embedded, location: forwarded to the pybind function
    - periodic: ``True`` identifies the two ends of every axis, so the array is
      computed on a torus; a sequence of booleans, one per axis, does so along
      the selected axes only. A periodic axis needs length at least 2. When
      every axis is periodic, ``maxdim`` can reach ``arr.ndim`` (the top class
      of the torus); otherwise it is capped at ``arr.ndim - 1``. With
      ``embedded``, only the axes that are not periodic are padded; ``top_dim``
      uses the duality of the torus
    - representatives: if ``True`` or ``"array"``, also return F₂ homology-cycle
      representatives. Each generator is matched to a row by dimension, birth
      and death (``-0.0`` and ``0.0`` alike). This option requires axes of at most
      32760, ``coeff=2``, and ``top_dim=False``.
    - n_threads: worker count. ``0`` (default) uses every core (limited by
      ``CRIPSER_NUM_THREADS``, read once per process; small inputs use
      fewer); a positive count is an upper bound, and ``1``, one thread, is
      the choice when several inputs are processed in parallel. The 2D path
      computes H0 and H1 on two threads even with ``1``.
    - threshold: compute only the subcomplex of cells whose filtration value is
      below ``threshold``, as the CLI ``--threshold`` does. Classes born below
      it are reported; those still alive at it have death ``threshold`` and
      no destroyer. ``None`` (default) or ``inf`` means no threshold.
    - inf_cutoff: convert deaths at or above half of DBL_MAX to np.inf (default True)
    - critical: if ``True`` (default), compute 3D/4D input from its critical
      cells; if ``False``, reduce every cell on one thread, as earlier
      versions did (CLI ``--no-critical``). The output is the same.
      ``top_dim=True`` takes its own shortcut either way
      where it applies, from critical cells only if ``True`` and with four or
      more workers. The environment variable
      ``CRIPSER_CRITICAL`` (``1`` or ``0``), read once per process, overrides
      this argument.
    - coeff: compute with coefficients in F_p for this prime p (below 2^31;
      default 2). Only 3D/4D input depends on it: for 1D and 2D input, H0,
      and the top dimension of input that is not a 3- or 4-torus, every p
      gives the same output. Not supported with ``representatives=True`` or ``"array"``.

    Returns
    - Normally, an np.ndarray of shape (n, 9) (or (n,11) in 4D case):
      [dim, birth, death, b_x, b_y, b_z, d_x, d_y, d_z].  With
      ``representatives=True`` or ``representatives="array"``, return ``(pairs, cycles)``.  ``cycles[i]`` is
      a generator at birth. If intervals have the same dimension and endpoints,
      their cycles can be assigned to rows with different spatial locations.
      Each cell gives its grid anchor and orientation as ``[x, y, z, cell_type]``
      (or ``[x, y, z, w, cell_type]`` in 4D). Embedded cycles use the padded grid.
    """
    filt = filtration.upper()
    if filt not in {"V", "T"}:
        raise ValueError(f"filtration must be 'V' or 'T', got {filtration!r}")
    arr = np.asarray(arr)
    if arr.ndim < 1 or arr.ndim > 4:
        raise ValueError("Expected a 1D-4D array")
    if not (np.issubdtype(arr.dtype, np.number) or arr.dtype == np.bool_):
        raise TypeError("Expected a numeric or boolean numpy array")
    # Promote other dtypes in NumPy to retain Fortran order. The native
    # overloads for these dtypes widen each value while copying into the double grid.
    if arr.dtype == np.bool_:
        arr = arr.astype(np.uint8, order="A")
    direct = arr.dtype in _DIRECT_DTYPES and (arr.flags.c_contiguous or arr.flags.f_contiguous)
    if not arr.flags.aligned or (arr.dtype != np.float64 and not direct):
        arr = arr.astype(np.float64)
    kwargs = dict(
        maxdim=maxdim,
        top_dim=top_dim,
        embedded=embedded,
        periodic=periodic,
        location=location,
        representatives=representatives,
        n_threads=n_threads,
        critical=critical,
        coeff=coeff,
        inf_cutoff=bool(inf_cutoff),
    )
    if threshold is not None:
        kwargs["threshold"] = float(threshold)
    if filt == "T":
        out = computePH_T(arr, **kwargs)
    else:
        out = computePH(arr, **kwargs)
    return out


def to_gudhi_diagrams(
    ph: "np.ndarray | torch.Tensor",
    *,
    maxdim: int | None = None,
    include_empty: bool = True,
) -> List[np.ndarray]:
    """Convert CubicalRipser output to GUDHI diagrams (list of arrays).

    Parameters
    - ph: array of shape (n, 9) (or (n,11) for 4D) from `computePH`, or a torch tensor.
    - maxdim: if given, include dimensions [0..maxdim]; otherwise infer from data.
    - include_empty: if True, include empty arrays for missing dimensions.

    Returns
    - List[np.ndarray], where entry i is an array of shape (k_i, 2)
      of (birth, death) pairs for H_i. DBL_MAX and -DBL_MAX, which stand for
      infinite values, are converted to np.inf and -np.inf.
    """
    a = _numpy_table(ph)
    if a.ndim != 2 or a.shape[1] < 3:
        raise ValueError("Expected (n, 9) or at least (n, 3) array from computePH")

    dims = a[:, 0].astype(int, copy=False)
    ends = _with_infinities(a[:, 1:3])

    if maxdim is None:
        maxdim = int(dims.max()) if a.size else 0

    diagrams: List[np.ndarray] = []
    for k in range(maxdim + 1):
        sel = dims == k
        if not sel.any():
            if include_empty:
                diagrams.append(np.empty((0, 2), dtype=np.float64))
            continue
        diagrams.append(ends[sel])
    return diagrams


def to_gudhi_persistence(
    ph: "np.ndarray | torch.Tensor",
) -> List[Tuple[int, Tuple[float, float]]]:
    """Convert CubicalRipser output to GUDHI's `SimplexTree.persistence()`-like list.

    Returns
    - List of tuples: (dim, (birth, death)), with DBL_MAX converted to np.inf and
      -DBL_MAX to -np.inf.
    """
    a = _numpy_table(ph)
    if a.ndim != 2 or a.shape[1] < 3:
        raise ValueError("Expected (n, 9) or at least (n, 3) array from computePH")
    dims = a[:, 0].astype(int, copy=False)
    births, deaths = _with_infinities(a[:, 1:3]).T
    return [
        (dim, (birth, death))
        for dim, birth, death in zip(dims.tolist(), births.tolist(), deaths.tolist())
    ]


def group_by_dim(
    ph: "np.ndarray | torch.Tensor",
    *,
    maxdim: int | None = None,
) -> "List[np.ndarray] | List[torch.Tensor]":
    """Group full rows by homology dimension.

    Parameters
    - ph: array of shape (n, 9) (or (n, 11) for 4D) from `computePH`, or a torch
      tensor, whose groups are tensors with a gradient.
    - maxdim: if given, return the groups of dimensions [0..maxdim], empty where
      there is no interval; otherwise up to the largest dimension in `ph`. So
      ``h0, h1 = group_by_dim(ph, maxdim=1)`` works for every image.

    Returns
    - List of subarrays (each with the same columns), ordered by increasing dimension.
    """
    a = ph if _is_tensor(ph) else np.asarray(ph)
    if a.ndim != 2 or a.shape[1] not in (9, 11):
        raise ValueError("Expected (n, 9) or (n, 11) array from computePH")
    dims = (_numpy_table(a[:, 0]) if _is_tensor(a) else a[:, 0]).astype(int, copy=False)
    if maxdim is None:
        maxdim = int(dims.max()) if dims.size else 0
    return [_rows(a, np.flatnonzero(dims == k)) for k in range(maxdim + 1)]


def finite_lifetimes(
    ph: "np.ndarray | torch.Tensor", dim: int | None = None
) -> "np.ndarray | torch.Tensor":
    """Return the lifetimes of the finite intervals, of dimension `dim` if given.

    For a torch tensor the result is a tensor, differentiable with respect to `ph`.
    DBL_MAX and -DBL_MAX count as infinite.
    """
    if not _is_tensor(ph):
        ph = np.asarray(ph)
    if ph.ndim != 2 or ph.shape[1] < 3:
        raise ValueError("Expected a PH table of shape (n, >=3)")
    table = ph.detach() if _is_tensor(ph) else ph
    finite = (abs(table[:, 1:3]) < _infinite_from(table)).all(1)
    if dim is not None:
        finite = finite & (table[:, 0] == int(dim))
    return ph[finite, 2] - ph[finite, 1]


Range = Tuple[Union[float, None], Union[float, None]]


def _inside_points(table: np.ndarray, shape: Sequence[int]) -> np.ndarray:
    """A pixel in the feature of each interval, or -1 where no end point is in the image.

    The creator of H0 is the extreme pixel of the component, and the destroyer of the
    top dimension is that of the hole or void. Other dimensions have only saddles.
    """
    ndim = len(shape)
    width = (table.shape[1] - 3) // 2
    if not 1 <= ndim <= width:
        raise ValueError("`ph` has no coordinates for an image of this shape.")
    creators = table[:, 3:3 + ndim].astype(np.int64)
    destroyers = table[:, 3 + width:3 + width + ndim].astype(np.int64)

    def in_image(points):
        return np.all((points >= 0) & (points < shape), axis=1)

    top = (table[:, 0] == ndim - 1) & (ndim > 1) & in_image(destroyers)
    points = np.where(top[:, None], destroyers, creators)
    points[~in_image(points)] = -1
    return points


def select_pairs(
    ph: "np.ndarray | torch.Tensor",
    *,
    dim: int | Sequence[int] | None = None,
    birth_range: Range | None = None,
    death_range: Range | None = None,
    life_range: Range | None = None,
    finite: bool = False,
    mask: np.ndarray | None = None,
    top: int | None = None,
    return_index: bool = False,
) -> "np.ndarray | torch.Tensor | tuple[np.ndarray | torch.Tensor, np.ndarray]":
    """Select intervals of a PH table by dimension, values, place, and rank.

    An interval is kept if it meets every condition given.

    Parameters
    - ph: PH table with columns `[dim, birth, death, ...]`, an array or a torch tensor.
    - dim: homology dimension, or several.
    - birth_range, death_range, life_range: `(min, max)` of the birth, the death, and
      the lifetime `death - birth`, both included; `None` in place of a number leaves
      that side open. `life_range=(0.2, None)` keeps lifetimes of at least 0.2.
    - finite: leave out intervals with an infinite birth or death.
    - mask: array of the shape of the image, nonzero in a region of interest. Keeps the
      intervals with their feature there: the creator, or for the top dimension (holes
      of an image, voids of a volume) the destroyer, which lies inside the hole. A hole
      that is never filled has only its creator.
    - top: keep this many of the longest remaining intervals, the longest first.
      Infinite intervals come before the others. Ties keep the order of the table.
    - return_index: also return the positions of the selected rows in `ph`, for example
      to select the cycles of ``compute_ph(..., representatives=True)``.

    Returns
    - The selected rows, in the order of `ph` unless `top` is given; with a gradient for
      a tensor. With `return_index`, the pair `(rows, index)`.
    """
    table = _numpy_table(ph)
    if table.ndim != 2 or table.shape[1] < 3:
        raise ValueError("Expected a PH table of shape (n, >=3)")
    births, deaths = _with_infinities(table[:, 1:3]).T
    with np.errstate(invalid="ignore"):
        lifetimes = np.where(births == deaths, 0.0, deaths - births)
    keep = np.ones(len(table), dtype=bool)
    if dim is not None:
        keep &= np.isin(table[:, 0], np.atleast_1d(dim))
    for name, values, limits in (("birth_range", births, birth_range),
                                 ("death_range", deaths, death_range),
                                 ("life_range", lifetimes, life_range)):
        if limits is None:
            continue
        low, high = limits
        low, high = -np.inf if low is None else low, np.inf if high is None else high
        if not low <= high:
            raise ValueError(f"`{name}` must satisfy min <= max.")
        keep &= (values >= low) & (values <= high)
    if finite:
        keep &= np.isfinite(births) & np.isfinite(deaths)
    if mask is not None:
        region = np.asarray(mask) != 0
        points = _inside_points(table, region.shape)
        located = np.flatnonzero(points[:, 0] >= 0)
        in_region = np.zeros(len(table), dtype=bool)
        in_region[located] = region[tuple(points[located].T)]
        keep &= in_region
    index = np.flatnonzero(keep)
    if top is not None:
        if top < 0:
            raise ValueError("`top` must be >= 0.")
        index = index[np.argsort(-lifetimes[index], kind="stable")[:top]]
    selected = _rows(ph if _is_tensor(ph) else np.asarray(ph), index)
    return (selected, index) if return_index else selected


def betti_numbers(
    mask: np.ndarray,
    *,
    filtration: str = "T",
    n_threads: int = 0,
) -> np.ndarray:
    """Count the components, loops and voids of a binary image or volume.

    Parameters
    - mask: array with 1 to 4 axes, nonzero in the foreground.
    - filtration: with ``"T"`` (default) pixels that touch diagonally are connected,
      with ``"V"`` they are not.
    - n_threads: worker count, as in :func:`compute_ph`.

    Returns
    - Integer array with one Betti number for each axis of `mask`: the number of
      components, then for two axes that of holes, and for three those of tunnels
      and of voids.

    `cripser.torch.betti_numbers` counts for a batch of masks in a tensor.
    """
    filt = filtration.upper()
    if filt not in {"V", "T"}:
        raise ValueError(f"filtration must be 'V' or 'T', got {filtration!r}")
    a = np.asarray(mask)
    if a.ndim < 1 or a.ndim > 4:
        raise ValueError("Expected a 1D-4D array")
    if 0 in a.shape:
        raise ValueError("every axis must be non-empty")
    if sum(s > 1 for s in a.shape) <= 3:
        if a.dtype in (np.bool_, np.uint8, np.int8):
            binary = a.view(np.uint8)
        else:
            binary = (a != 0).view(np.uint8)
        return bettiNumbers(
            binary, spatial_dims=a.ndim, tconstruction=(filt == "T"),
            maxdim=a.ndim - 1, n_threads=n_threads,
        )
    foreground = a != 0
    # In 4D without singleton axes, foreground enters at 0 and background at 1 (excluded).
    ph = compute_ph(np.logical_not(foreground, order="A").view(np.uint8), filtration=filt,
                    maxdim=3, threshold=1.0, n_threads=n_threads)
    return np.bincount(ph[:, 0].astype(np.int64), minlength=a.ndim)


def _available_threads() -> int:
    """The workers that ``n_threads=0`` stands for."""
    try:
        cores = len(os.sched_getaffinity(0))
    except AttributeError:  # not on every system
        cores = os.cpu_count() or 1
    limit = os.environ.get("CRIPSER_NUM_THREADS", "")
    return min(cores, int(limit)) if limit.isdigit() and int(limit) > 0 else cores


def compute_ph_batch(
    arrays: Iterable[np.ndarray],
    *,
    n_jobs: int | None = None,
    n_threads: int | None = None,
    **options: Any,
) -> list:
    """Compute persistent homology of several arrays at the same time.

    The result is that of ``[compute_ph(a, **options) for a in arrays]``. Many small
    arrays take a small part of the time, since each uses only a few cores alone.

    Parameters
    - arrays: any iterable of 1D-4D arrays, which can differ in shape. An array counts
      as the stack of its entries along the first axis.
    - n_jobs: how many arrays to compute at a time. Defaults to the number of cores,
      limited by ``CRIPSER_NUM_THREADS``, or of arrays if there are fewer. Each needs
      its own memory, so give a smaller number for large volumes.
    - n_threads: workers for each array; by default the cores are shared among the
      ``n_jobs``, at least one each.
    - options: the other options of :func:`compute_ph`.

    Returns
    - A list with the output of :func:`compute_ph` for each array, in order.

    `cripser.torch.compute_ph_batch` is the differentiable version for tensors.
    """
    available = _available_threads()
    if n_jobs is None:
        count = len(arrays) if isinstance(arrays, Sized) else available
        jobs = max(1, min(available, count))
    else:
        jobs = operator.index(n_jobs)
    if jobs < 1:
        raise ValueError("`n_jobs` must be >= 1.")
    options["n_threads"] = max(1, available // jobs) if n_threads is None else n_threads
    if jobs == 1:
        return [compute_ph(a, **options) for a in arrays]
    results: list = []
    waiting: deque = deque()
    with ThreadPoolExecutor(jobs) as executor:
        try:
            for a in arrays:
                # Take few arrays ahead of time, since an iterable may load them one by one.
                if len(waiting) == 2 * jobs:
                    results.append(waiting.popleft().result())
                waiting.append(executor.submit(compute_ph, a, **options))
            results.extend(future.result() for future in waiting)
        except BaseException:
            for future in waiting:
                future.cancel()
            raise
    return results

