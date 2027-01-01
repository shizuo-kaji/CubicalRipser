# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""Perseus 6 CLI on top-dimensional cell values over F₂."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

import numpy as np


def prepare_perseus(
    software: Path, work: Path, values: np.ndarray
) -> tuple[list[str], Callable[[], np.ndarray]]:
    binary = software / "perseus" / ("perseus.exe" if os.name == "nt" else "perseus")
    if not binary.is_file():
        raise FileNotFoundError(f"Build the Perseus 6 CLI in {binary.parent}")

    source = work / "image.npy"
    np.save(source, values, allow_pickle=False)
    command = [str(binary), "npy", str(source), "--coeff", "2", "--maxdim",
               str(values.ndim - 1), "--print", "perseus"]

    def read_pairs() -> np.ndarray:
        pairs = np.loadtxt(work / "stdout.txt", ndmin=2)
        if pairs.shape[1] != 3:
            raise ValueError("expected Perseus dimension, birth and death columns")
        # The comparison uses uint8 intensities; -1 denotes an infinite death.
        pairs[pairs[:, 2] == -1, 2] = np.inf
        return pairs

    return command, read_pairs
