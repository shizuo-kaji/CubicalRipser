# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""Run the GUDHI Python bindings in a fresh benchmark process."""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path
import sys
from typing import Callable

import numpy as np


def prepare_gudhi(
    software: Path, work: Path, values: np.ndarray, *, construction: str
) -> tuple[list[str], Callable[[], np.ndarray]]:
    if construction not in ("V", "T"):
        raise ValueError("GUDHI construction must be V or T")
    if find_spec("gudhi") is None:
        raise ModuleNotFoundError("Install GUDHI in the benchmark interpreter with python -m pip install gudhi")

    np.save(work / "image.npy", values)
    command = [sys.executable, str(Path(__file__).resolve()), construction]
    return command, lambda: np.load(work / "pairs.npy", allow_pickle=False)


def _run(construction: str) -> None:
    import gudhi

    image = np.load("image.npy", allow_pickle=False)
    if construction == "V":
        complex_ = gudhi.CubicalComplex(vertices=image)
    else:
        complex_ = gudhi.CubicalComplex(top_dimensional_cells=image)
    complex_.compute_persistence(homology_coeff_field=2, min_persistence=0)

    rows = []
    for degree in range(image.ndim):
        pairs = complex_.persistence_intervals_in_dimension(degree)
        rows.append(np.column_stack((np.full(len(pairs), degree), pairs)))
    np.save("pairs.npy", np.concatenate(rows))


if __name__ == "__main__":
    _run(sys.argv[1])
