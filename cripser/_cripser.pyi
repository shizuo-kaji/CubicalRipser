# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""Types of the compiled extension (src/cubicalripser_pybind.cpp, src/zigzag_pybind.cpp)."""

from typing import Any, Literal, Sequence, overload

import numpy as np

__version__: str
_source_digest: str

_Cycles = list[list[list[int]]]
_ArrayCycles = list[np.ndarray]
_Representatives = bool | Literal["array"]

@overload
def computePH(
    arr: np.ndarray, maxdim: int = 3, top_dim: bool = False, embedded: bool = False,
    location: str = "yes", representatives: Literal[False] = False, n_threads: int = 0,
    threshold: float = ..., periodic: bool | Sequence[bool] = False, critical: bool = True,
    coeff: int = 2, inf_cutoff: bool = False,
) -> np.ndarray: ...
@overload
def computePH(
    arr: np.ndarray, maxdim: int = 3, top_dim: bool = False, embedded: bool = False,
    location: str = "yes", *, representatives: Literal[True], n_threads: int = 0,
    threshold: float = ..., periodic: bool | Sequence[bool] = False, critical: bool = True,
    coeff: int = 2, inf_cutoff: bool = False,
) -> tuple[np.ndarray, _Cycles]: ...
@overload
def computePH(
    arr: np.ndarray, maxdim: int, top_dim: bool, embedded: bool,
    location: str, representatives: Literal[True], n_threads: int = 0,
    threshold: float = ..., periodic: bool | Sequence[bool] = False, critical: bool = True,
    coeff: int = 2, inf_cutoff: bool = False,
) -> tuple[np.ndarray, _Cycles]: ...
@overload
def computePH(
    arr: np.ndarray, maxdim: int = 3, top_dim: bool = False, embedded: bool = False,
    location: str = "yes", *, representatives: Literal["array"], n_threads: int = 0,
    threshold: float = ..., periodic: bool | Sequence[bool] = False, critical: bool = True,
    coeff: int = 2, inf_cutoff: bool = False,
) -> tuple[np.ndarray, _ArrayCycles]: ...
@overload
def computePH(
    arr: np.ndarray, maxdim: int, top_dim: bool, embedded: bool,
    location: str, representatives: Literal["array"], n_threads: int = 0,
    threshold: float = ..., periodic: bool | Sequence[bool] = False, critical: bool = True,
    coeff: int = 2, inf_cutoff: bool = False,
) -> tuple[np.ndarray, _ArrayCycles]: ...
@overload
def computePH(
    arr: np.ndarray, maxdim: int = 3, top_dim: bool = False, embedded: bool = False,
    location: str = "yes", representatives: _Representatives = False, n_threads: int = 0,
    threshold: float = ..., periodic: bool | Sequence[bool] = False, critical: bool = True,
    coeff: int = 2, inf_cutoff: bool = False,
) -> np.ndarray | tuple[np.ndarray, _Cycles] | tuple[np.ndarray, _ArrayCycles]: ...

@overload
def computePH_T(
    arr: np.ndarray, maxdim: int = 3, top_dim: bool = False, embedded: bool = False,
    location: str = "yes", representatives: Literal[False] = False, n_threads: int = 0,
    threshold: float = ..., periodic: bool | Sequence[bool] = False, critical: bool = True,
    coeff: int = 2, inf_cutoff: bool = False,
) -> np.ndarray: ...
@overload
def computePH_T(
    arr: np.ndarray, maxdim: int = 3, top_dim: bool = False, embedded: bool = False,
    location: str = "yes", *, representatives: Literal[True], n_threads: int = 0,
    threshold: float = ..., periodic: bool | Sequence[bool] = False, critical: bool = True,
    coeff: int = 2, inf_cutoff: bool = False,
) -> tuple[np.ndarray, _Cycles]: ...
@overload
def computePH_T(
    arr: np.ndarray, maxdim: int, top_dim: bool, embedded: bool,
    location: str, representatives: Literal[True], n_threads: int = 0,
    threshold: float = ..., periodic: bool | Sequence[bool] = False, critical: bool = True,
    coeff: int = 2, inf_cutoff: bool = False,
) -> tuple[np.ndarray, _Cycles]: ...
@overload
def computePH_T(
    arr: np.ndarray, maxdim: int = 3, top_dim: bool = False, embedded: bool = False,
    location: str = "yes", *, representatives: Literal["array"], n_threads: int = 0,
    threshold: float = ..., periodic: bool | Sequence[bool] = False, critical: bool = True,
    coeff: int = 2, inf_cutoff: bool = False,
) -> tuple[np.ndarray, _ArrayCycles]: ...
@overload
def computePH_T(
    arr: np.ndarray, maxdim: int, top_dim: bool, embedded: bool,
    location: str, representatives: Literal["array"], n_threads: int = 0,
    threshold: float = ..., periodic: bool | Sequence[bool] = False, critical: bool = True,
    coeff: int = 2, inf_cutoff: bool = False,
) -> tuple[np.ndarray, _ArrayCycles]: ...
@overload
def computePH_T(
    arr: np.ndarray, maxdim: int = 3, top_dim: bool = False, embedded: bool = False,
    location: str = "yes", representatives: _Representatives = False, n_threads: int = 0,
    threshold: float = ..., periodic: bool | Sequence[bool] = False, critical: bool = True,
    coeff: int = 2, inf_cutoff: bool = False,
) -> np.ndarray | tuple[np.ndarray, _Cycles] | tuple[np.ndarray, _ArrayCycles]: ...

def computeZigzag(
    masks: np.ndarray, tconstruction: bool = False, union_connect: bool = False,
    maxdim: int = 3, exhaustive: bool = True, coeff: int = 2,
) -> np.ndarray: ...

def eulerCurve(
    arr: np.ndarray, grid: np.ndarray, average: bool = True, tconstruction: bool = False,
    periodic: bool | Sequence[bool] = False, n_threads: int = 0,
) -> np.ndarray: ...

def eulerGradient(
    arr: np.ndarray, grid: np.ndarray, weight: np.ndarray, tconstruction: bool = False,
    periodic: bool | Sequence[bool] = False, n_threads: int = 0,
) -> np.ndarray: ...

def bettiNumbers(
    masks: np.ndarray | Any, spatial_dims: int = 2, tconstruction: bool = True,
    maxdim: int = 2, n_threads: int = 0,
) -> np.ndarray: ...

def persistenceImageFactors(
    births: np.ndarray, lifetimes: np.ndarray,
    birth_centers: np.ndarray, life_centers: np.ndarray,
    sigma: float, weight_power: float,
    out_birth: np.ndarray, out_life: np.ndarray,
    n_threads: int = 0,
) -> None: ...

def landscapeCandidates(
    dims: np.ndarray, births: np.ndarray, deaths: np.ndarray,
    target_dim: int, inf_cutoff: float, centers: np.ndarray,
    n_layers: int, n_threads: int = 0,
) -> np.ndarray: ...
