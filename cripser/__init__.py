# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""Python package for CubicalRipser bindings and utilities.

This package exposes the native implementation from ``._cripser`` as a
stable import path ``cripser.computePH`` and provides helpers in
``cripser.utils``.
"""

from importlib import import_module as _import_module
from typing import TYPE_CHECKING as _TYPE_CHECKING

from . import _build_check, _cripser

# Before anything else uses the extension.
_build_check.require_current(_cripser)

# Preserve attributes that the former wildcard import exposed outside __all__.
from .utils import ArrayLike, List, Sequence, Tuple, Union, annotations, np, product
from .utils import (
    betti_numbers,
    compute_ph,
    compute_ph_batch,
    dual_embedding,
    finite_lifetimes,
    group_by_dim,
    select_pairs,
    to_gudhi_diagrams,
    to_gudhi_persistence,
)
from ._cripser import computePH, computePH_T, __version__  # type: ignore
from .image_loader import (
    detect_format,
    load_dipha_complex,
    save_dipha_complex,
    load_perseus,
    save_perseus,
    load_image,
    load_series,
    save_image,
)
from .transform import SUPPORTED_TRANSFORMS, binarize, apply_transform, preprocess_image
from .vectorization import create_PH_histogram_volume, fit_persistence_image, persistence_image
from .curves import (
    PERSISTENCE_STATISTICS,
    betti_curve,
    euler_curve,
    euler_transform,
    fit_curves,
    persistence_landscape,
    persistence_statistics,
)
from .zigzag import compute_zigzag
from . import datasets as datasets  # "as": type checkers take the name as public
from . import tcripser as tcripser  # cripser.tcripser.computePH, the former name of computePH_T
from .plots import (
    plot_barcode,
    plot_curves,
    plot_cycle,
    plot_cycles,
    plot_diagrams,
    plot_features,
    plot_persistence_image,
)

if _TYPE_CHECKING:  # loaded on first use by __getattr__
    from . import torch as torch
    from .distance import wasserstein_distance
    from .torch_utils import compute_ph_torch


_OPTIONAL_MODULES = {
    "torch": "torch",
    "compute_ph_torch": "torch_utils",
    "wasserstein_distance": "distance",
}


def _torch_required(*args, **kwargs):
    raise ImportError("PyTorch is required for `compute_ph_torch`.")


def _distance_deps_required(*args, **kwargs):
    raise ImportError("PyTorch and POT (`ot`) are required for `wasserstein_distance`.")


def __getattr__(name):
    module_name = _OPTIONAL_MODULES.get(name)
    if module_name is None:
        if name not in {"distance", "torch_utils"}:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
        module_name = name
    try:
        module = _import_module("." + module_name, __name__)
    except ModuleNotFoundError as exc:
        if exc.name != "torch" and not (module_name == "distance" and exc.name == "ot"):
            raise
        if name == module_name:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
        result = _torch_required if module_name == "torch_utils" else _distance_deps_required
    else:
        result = module if name == module_name else getattr(module, name)
    globals()[name] = result
    return result


def __dir__():
    return sorted(set(globals()) | _OPTIONAL_MODULES.keys() | set(_OPTIONAL_MODULES.values()))


__all__ = ["computePH", "computePH_T",
    "__version__", "compute_ph",
    "compute_ph_batch",
    "betti_numbers",
    "select_pairs",
    "compute_zigzag",
    "dual_embedding",
    "to_gudhi_diagrams",
    "to_gudhi_persistence",
    "group_by_dim",
    "detect_format",
    "load_dipha_complex",
    "save_dipha_complex",
    "load_perseus",
    "save_perseus",
    "load_image",
    "load_series",
    "save_image",
    "SUPPORTED_TRANSFORMS",
    "binarize",
    "apply_transform",
    "preprocess_image",
    "create_PH_histogram_volume",
    "fit_persistence_image",
    "persistence_image",
    "fit_curves",
    "betti_curve",
    "persistence_landscape",
    "euler_curve",
    "euler_transform",
    "persistence_statistics",
    "PERSISTENCE_STATISTICS",
    "compute_ph_torch",
    "finite_lifetimes",
    "wasserstein_distance",
    "plot_cycle",
    "plot_cycles",
    "plot_diagrams",
    "plot_features",
    "plot_barcode",
    "plot_curves",
    "plot_persistence_image"]
