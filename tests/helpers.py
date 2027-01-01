# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""Shared by the test files."""

import itertools

import numpy as np
import pytest

BIG = np.finfo(np.float64).max
FILTRATIONS = ("V", "T")


def rows(table):
    """The rows of a table without their order."""
    return sorted(map(tuple, np.asarray(table).tolist()))


def intervals(table, dim=None):
    """The rows [dim, birth, death], of one dimension if it is given."""
    return rows(table[slice(None) if dim is None else table[:, 0] == dim, :3])


def locations(table):
    """The creators and the destroyers."""
    k = (table.shape[1] - 3) // 2
    return table[:, 3:3 + k].astype(np.int64), table[:, 3 + k:].astype(np.int64)


def periodic_axes(shape):
    """Every choice of periodic axes, which need two entries, for this shape."""
    return itertools.product(*([False, True] if n > 1 else [False] for n in shape))


# Functions that take a table as an array or as a tensor.
KINDS = pytest.mark.parametrize("kind", ["numpy", "torch"])


def as_input(table, kind="torch"):
    if kind == "numpy":
        return np.asarray(table, dtype=np.float64)
    torch = pytest.importorskip("torch")
    return torch.tensor(np.asarray(table), dtype=torch.float64)


def mps_works():
    """Whether MPS can hold a tensor: some virtual machines only report that it is available."""
    import torch

    mps = getattr(torch.backends, "mps", None)
    if mps is None or not mps.is_available():
        return False
    try:
        return torch.ones(1, device="mps").item() == 1
    except RuntimeError:
        return False


def torch_devices():
    import torch

    return ["cpu"] + ["cuda"] * torch.cuda.is_available() + ["mps"] * mps_works()
