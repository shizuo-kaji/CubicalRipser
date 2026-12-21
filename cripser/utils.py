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

from typing import List, Sequence, Tuple, Union
from itertools import product

import numpy as np
from ._cripser import computePH, computePH_T, __version__  # type: ignore

ArrayLike = Union[np.ndarray, Sequence[float], Sequence[Sequence[float]]]


_INF_CUTOFF = np.finfo(np.float64).max / 2.0  # heuristic to detect DBL_MAX


def _normalize_deaths(deaths: np.ndarray, *, copy: bool = False) -> np.ndarray:
    """Replace raw essential deaths in place, or return a converted copy."""
    mask = deaths >= _INF_CUTOFF
    if copy:
        return np.where(mask, np.inf, deaths)
    if mask.any():
        deaths[mask] = np.inf
    return deaths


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


def compute_ph(
    arr: np.ndarray,
    *,
    filtration: str = "V",
    maxdim: int = 3,
    top_dim: bool = False,
    embedded: bool = False,
    periodic: bool | Sequence[bool] = False,
    location: str = "yes",
    representatives: bool = False,
    n_threads: int = 0,
    threshold: float | None = None,
    inf_cutoff: bool = True,
    critical: bool = True,
    coeff: int = 2,
) -> np.ndarray | tuple[np.ndarray, list[list[list[int]]]]:
    """Compute persistent homology using `cripser` or `tcripser`.

    Parameters
    - arr: numeric numpy array (1D/2D/3D/4D); contiguous float32 and float64 inputs are read directly
    - maxdim, top_dim, embedded, location: forwarded to the pybind function
    - periodic: ``True`` identifies the two ends of every axis, so the array is
      computed on a torus; a sequence of booleans, one per axis, does so along
      the selected axes only. A periodic axis needs length at least 2. When
      every axis is periodic, ``maxdim`` can reach ``arr.ndim`` (the top class
      of the torus); otherwise it is capped at ``arr.ndim - 1``. With
      ``embedded``, only the axes that are not periodic are padded; ``top_dim``
      uses the duality of the torus
    - representatives: if ``True``, also return F₂ homology-cycle
      representatives. Each generator is matched to a row by dimension, birth
      and death (``-0.0`` and ``0.0`` alike). This option is incompatible with
      ``top_dim=True``.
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
      versions did (CLI ``--no-critical``). The output is the same. For
      3D/4D input, periodic axes and ``representatives=True`` reduce every
      cell either way; ``top_dim=True`` takes its own shortcut either way
      where it applies. The environment variable
      ``CRIPSER_CRITICAL`` (``1`` or ``0``), read once per process, overrides
      this argument.
    - coeff: compute with coefficients in F_p for this prime p (below 2^31;
      default 2). Only 3D/4D input depends on it: for 1D and 2D input, H0,
      and the top dimension of input that is not a 3- or 4-torus, every p
      gives the same output. Not supported with ``representatives=True``.

    Returns
    - Normally, an np.ndarray of shape (n, 9) (or (n,11) in 4D case):
      [dim, birth, death, b_x, b_y, b_z, d_x, d_y, d_z].  With
      ``representatives=True``, return ``(pairs, cycles)``.  ``cycles[i]`` is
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
    if not np.issubdtype(arr.dtype, np.number):
        raise TypeError("Expected a numeric numpy array")
    # Promote other dtypes in NumPy to retain Fortran order. The native
    # float32 overload widens each value while copying into the double grid.
    direct_float = arr.dtype == np.float32 and (arr.flags.c_contiguous or arr.flags.f_contiguous)
    if not arr.flags.aligned or (arr.dtype != np.float64 and not direct_float):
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
    )
    if threshold is not None:
        kwargs["threshold"] = float(threshold)
    if filt == "T":
        out = computePH_T(arr, **kwargs)
    else:
        out = computePH(arr, **kwargs)
    cycles = None
    if representatives:
        out, cycles = out
    if inf_cutoff:
        _normalize_deaths(out[:, 2])
    if representatives:
        return out, cycles
    return out


def to_gudhi_diagrams(
    ph: np.ndarray,
    *,
    maxdim: int | None = None,
    include_empty: bool = True,
) -> List[np.ndarray]:
    """Convert CubicalRipser output to GUDHI diagrams (list of arrays).

    Parameters
    - ph: array of shape (n, 9) (or (n,11) for 4D) from `computePH`.
    - maxdim: if given, include dimensions [0..maxdim]; otherwise infer from data.
    - include_empty: if True, include empty arrays for missing dimensions.

    Returns
    - List[np.ndarray], where entry i is an array of shape (k_i, 2)
      of (birth, death) pairs for H_i. Deaths at DBL_MAX are converted to np.inf.
    """
    a = np.asarray(ph)
    if a.ndim != 2 or a.shape[1] < 3:
        raise ValueError("Expected (n, 9) or at least (n, 3) array from computePH")

    dims = a[:, 0].astype(int, copy=False)
    b = a[:, 1]
    d = a[:, 2]

    if maxdim is None:
        maxdim = int(dims.max()) if a.size else 0

    diagrams: List[np.ndarray] = []
    for k in range(maxdim + 1):
        sel = dims == k
        if not sel.any():
            if include_empty:
                diagrams.append(np.empty((0, 2), dtype=np.float64))
            continue
        pairs = np.column_stack((b[sel], d[sel])).astype(np.float64, copy=False)
        _normalize_deaths(pairs[:, 1])
        diagrams.append(pairs)
    return diagrams


def to_gudhi_persistence(ph: np.ndarray) -> List[Tuple[int, Tuple[float, float]]]:
    """Convert CubicalRipser output to GUDHI's `SimplexTree.persistence()`-like list.

    Returns
    - List of tuples: (dim, (birth, death)), with death converted to np.inf when appropriate.
    """
    a = np.asarray(ph)
    if a.ndim != 2 or a.shape[1] < 3:
        raise ValueError("Expected (n, 9) or at least (n, 3) array from computePH")
    dims = a[:, 0].astype(int, copy=False)
    births = a[:, 1].astype(float, copy=False)
    deaths = _normalize_deaths(a[:, 2], copy=True)
    return [
        (dim, (birth, death))
        for dim, birth, death in zip(dims.tolist(), births.tolist(), deaths.tolist())
    ]


def group_by_dim(ph: np.ndarray) -> List[np.ndarray]:
    """Group full rows by homology dimension.

    Parameters
    - ph: array of shape (n, 9) (or (n, 11) for 4D) from `computePH`.

    Returns
    - List of subarrays (each with the same columns), ordered by increasing dimension.
    """
    a = np.asarray(ph)
    if a.ndim != 2 or a.shape[1] not in (9, 11):
        raise ValueError("Expected (n, 9) or (n, 11) array from computePH")
    dims = a[:, 0].astype(int, copy=False)
    maxdim = int(dims.max()) if a.size else 0
    groups: List[np.ndarray] = []
    for k in range(maxdim + 1):
        groups.append(a[dims == k])
    return groups
