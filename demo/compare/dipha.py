# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""DIPHA image input and persistence-diagram output."""

from __future__ import annotations

import os
import struct
from pathlib import Path
from typing import Callable

import numpy as np


def read_dipha_diagram(path: Path) -> np.ndarray:
    """Read dimension, birth and death triples, restoring infinite deaths."""
    record = np.dtype([("dimension", "<i8"), ("birth", "<f8"), ("death", "<f8")])
    with path.open("rb") as stream:
        header = stream.read(24)
        if len(header) != 24:
            raise ValueError(f"Incomplete DIPHA diagram header in {path}")
        magic, file_type, count = struct.unpack("<qqq", header)
        if (magic, file_type) != (8067171840, 2):
            raise ValueError(f"Invalid DIPHA diagram header in {path}")
        if count < 0 or path.stat().st_size != 24 + count * record.itemsize:
            raise ValueError(f"DIPHA interval count disagrees with file size in {path}")
        rows = np.fromfile(stream, dtype=record, count=count)
    diagram = np.column_stack((rows["dimension"], rows["birth"], rows["death"]))
    essential = rows["dimension"] < 0
    diagram[essential, 0] = -rows["dimension"][essential] - 1
    diagram[essential, 2] = np.inf
    return diagram


def prepare_dipha(
    software: Path, work: Path, values: np.ndarray
) -> tuple[list[str], Callable[[], np.ndarray]]:
    """Prepare a single MPI rank on a lower-star image filtration."""
    from cripser import save_dipha_complex

    build = software / "dipha" / "build"
    name = "dipha.exe" if os.name == "nt" else "dipha"
    binary = build / name
    if not binary.is_file():
        binary = build / "Release" / name
    if not binary.is_file():
        raise FileNotFoundError(f"Build the Release executable {name} under {build}")
    source, target = work / "image.complex", work / "pairs.diagram"
    save_dipha_complex(values, source)
    return [str(binary), str(source), str(target)], lambda: read_dipha_diagram(target)
