# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""Persistent homology with periodic boundaries (computation on a torus).

Along a periodic axis the two ends of the array are adjacent.  Here are the
Betti numbers of the torus, GUDHI's PeriodicCubicalComplex when it is
installed, cyclic shifts, and the argument itself.  The tests of the top
dimension, the threshold, the locations, the duality, representatives, the
critical cells and the programs take periodic axes too, in their own files.
"""

from math import comb

import numpy as np
import pytest

from cripser import compute_ph, datasets
from helpers import intervals, locations, periodic_axes


@pytest.mark.parametrize("filtration", ["V", "T"])
def test_essential_classes_are_those_of_the_torus(filtration):
    # With m periodic axes, the space is an m-torus times a cube.
    for shape in ((7,), (5, 6), (2, 2), (4, 5, 3), (2, 3, 2), (3, 4, 3, 3)):
        arr = datasets.uniform_noise(shape, seed=0)
        for periodic in periodic_axes(shape):
            table = compute_ph(arr, filtration=filtration, maxdim=4, periodic=periodic)
            assert table[:, 0].max() <= arr.ndim - (not all(periodic))
            essential = table[np.isinf(table[:, 2])]
            m = sum(periodic)
            assert np.bincount(essential[:, 0].astype(int)).tolist() == [comb(m, k) for k in range(m + 1)]
            if all(periodic):  # the top class is born when the last top cell enters
                assert essential[essential[:, 0] == m, 1] == arr.max()


@pytest.mark.parametrize("filtration", ["V", "T"])
@pytest.mark.parametrize("shape", [
    (9,), (6, 7), (2, 5), (5, 4, 6), (2, 2, 2), (3, 3, 2, 3),
    (1, 9), (9, 1),  # a circle (V) or a ring of pixels (T)
    (2, 33000), (33000, 2),  # longer than the 15-bit cell encoding
], ids=lambda shape: "x".join(map(str, shape)))
def test_matches_gudhi(filtration, shape):
    gd = pytest.importorskip("gudhi", reason="GUDHI is required for this comparison")
    rng = np.random.default_rng(2)
    settings = [axes for axes in periodic_axes(shape) if any(axes)]
    for periodic in settings if max(shape) < 1000 else settings[-1:]:
        for levels in (None, 3):
            arr = datasets.uniform_noise(shape, levels=levels, seed=rng)
            table = compute_ph(arr, filtration=filtration, maxdim=4, periodic=periodic)
            cells = {"vertices" if filtration == "V" else "top_dimensional_cells": arr}
            cc = gd.PeriodicCubicalComplex(**cells, periodic_dimensions=list(periodic))
            pairs = cc.persistence(homology_coeff_field=2, min_persistence=0)
            assert intervals(table) == sorted((dim, *pair) for dim, pair in pairs if pair[0] != pair[1])


@pytest.mark.parametrize("filtration", ["V", "T"])
def test_cyclic_shift_moves_the_locations(filtration):
    # Distinct values: each creator and destroyer voxel is the unique voxel
    # with the birth or death value, so it moves with the shift.
    for shape in ((11,), (7, 8), (5, 4, 6), (3, 4, 3, 4)):
        arr = datasets.uniform_noise(shape, seed=3)
        shift = tuple(range(1, arr.ndim + 1))
        rolled = np.roll(arr, shift, axis=tuple(range(arr.ndim)))
        a, b = (compute_ph(x, filtration=filtration, maxdim=arr.ndim, periodic=True) for x in (arr, rolled))
        a, b = (t[np.lexsort((t[:, 2], t[:, 1], t[:, 0]))] for t in (a, b))
        np.testing.assert_array_equal(a[:, :3], b[:, :3])
        finite = np.isfinite(a[:, 2])
        for before, after, keep in zip(locations(a), locations(b), (slice(None), finite)):
            np.testing.assert_array_equal((before[keep, :arr.ndim] + shift) % shape, after[keep, :arr.ndim])


def test_the_periodic_argument(compute_ph_raw):
    arr = datasets.uniform_noise((6, 5, 4), seed=6)
    for value in (True, False):
        expected = compute_ph(arr, periodic=value)
        for form in ([value] * 3, (int(value),) * 3, np.full(3, value)):
            np.testing.assert_array_equal(compute_ph(arr, periodic=form), expected)
        np.testing.assert_array_equal(compute_ph_raw(arr, periodic=np.bool_(value)),
                                      compute_ph_raw(arr, periodic=value))
    np.testing.assert_array_equal(expected, compute_ph(arr))
    with pytest.raises(ValueError):
        compute_ph(arr, periodic=[True, False])
    with pytest.raises(TypeError):
        compute_ph(arr, periodic="yes")
    with pytest.raises(ValueError, match="length 1"):  # a periodic axis needs two entries
        compute_ph_raw(np.zeros((1, 6)), periodic=True)
    # 1D input has the 15-bit cell encoding, unlike 2D input, whose algorithm
    # is its own (test_matches_gudhi).
    with pytest.raises(ValueError, match="32760"):
        compute_ph_raw(np.zeros(33000), periodic=True)
