# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""Command-line adapters for HomCCube and diamorse."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

from .dipha import read_dipha_diagram


def prepare_homccube(
    software: Path, work: Path, values: np.ndarray
) -> tuple[list[str], Callable[[], np.ndarray]]:
    from cripser import save_dipha_complex

    root = software / "homccube"
    binary = root / "build" / "cr"
    if not binary.is_file():
        binary = root / "cr"
    if not binary.is_file():
        raise FileNotFoundError(f"Build the HomCCube cr executable in {root}/build or {root}")

    source, target = work / "image.complex", work / "pairs.diagram"
    save_dipha_complex(values, source)
    return [str(binary), "requested", str(source), str(target)], lambda: read_dipha_diagram(target)


def prepare_diamorse(
    software: Path, work: Path, values: np.ndarray
) -> tuple[list[list[str]], Callable[[], np.ndarray]]:
    if values.ndim != 3:
        raise ValueError("diamorse requires a 3D image")
    root = software / "diamorse" / "bin"
    for directory in (root / "native", root):
        field, pairs = directory / "VectorField", directory / "PersistencePairs"
        if field.is_file() and pairs.is_file():
            break
    else:
        raise FileNotFoundError(f"Build diamorse VectorField and PersistencePairs in {root}")
    try:
        from scipy.io import netcdf_file
    except ImportError as exc:
        raise FileNotFoundError("Install SciPy to write NetCDF3 images for diamorse") from exc

    with netcdf_file(work / "image.nc", "w", version=1) as nc:
        for axis, length in zip(("x", "y", "z"), values.shape):
            nc.createDimension(axis, length)
        # Classic NetCDF has signed bytes. A short preserves the full uint8 range.
        image = nc.createVariable("image", "h", ("z", "y", "x"))
        image[:] = values.T

    # Time both native programs, including their intermediate vector field.
    # Leave simplification disabled to retain every positive-length interval.
    commands = [
        [str(field), "image.nc", "field.nc"],
        [str(pairs), "image.nc", "field.nc", "pairs.txt"],
    ]

    def read_pairs() -> np.ndarray:
        return np.loadtxt(work / "pairs.txt", usecols=(2, 0, 1), ndmin=2)

    return commands, read_pairs
