# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""top_dim=True against the top dimension of the full computation.

The shortcut computes by duality, in which the counterpart of a value at
-DBL_MAX or -inf (DBL_MAX or +inf with embedded=True) never enters.  Such
input is computed in full.
"""

import numpy as np
import pytest

from cripser import compute_ph, datasets
from helpers import BIG, intervals, periodic_axes


def _check(arr, **options):
    """top_dim against the top dimension of the full computation, whose top dimension is returned."""
    top = compute_ph(arr, top_dim=True, **options)
    full = compute_ph(arr, maxdim=arr.ndim, **options)
    expected = full[full[:, 0] == arr.ndim - 1]
    assert np.all(top[:, 0] == arr.ndim - 1)
    if arr.ndim == 2:
        assert top.shape == expected.shape and top.tobytes() == expected.tobytes(), (arr.tolist(), options)
    else:
        assert intervals(top) == intervals(full, arr.ndim - 1), (arr.tolist(), options)
    return expected


@pytest.mark.parametrize("filtration", ["V", "T"])
@pytest.mark.parametrize("shape", [(9, 10), (2, 6), (7, 1), (5, 6, 7), (2, 3, 2), (6, 1, 7), (4, 3, 5, 4),
                                   (3, 3, 2, 3)], ids=lambda shape: "x".join(map(str, shape)))
def test_top_dim_is_the_top_dimension(filtration, shape):
    rng = np.random.default_rng(13)
    for periodic in periodic_axes(shape):
        for embedded in (False, True):
            for levels in (None, 3):
                arr = datasets.uniform_noise(shape, levels=levels, seed=rng)
                middle = (0.5 if levels is None else 1.0) * (-1 if embedded else 1)
                left_out = np.where(rng.random(shape) < 0.2, -np.inf if embedded else np.inf, arr)
                for values, threshold in ((arr, None), (arr, middle), (left_out, None)):
                    _check(values, filtration=filtration, periodic=periodic, embedded=embedded,
                           threshold=threshold)


def test_top_dim_of_1d_input_is_the_ordinary_computation():
    arr = np.random.default_rng(1).random(50)
    np.testing.assert_array_equal(compute_ph(arr, top_dim=True), compute_ph(arr))
    img = np.random.default_rng(2).random((12, 15))
    for filtration in ("V", "T"):
        expected = compute_ph(img, filtration=filtration, periodic=True, maxdim=2)
        expected = expected[expected[:, 0] == 1]
        for maxdim in (0, 1, 2, 256):
            got = compute_ph(img, filtration=filtration, periodic=True, top_dim=True, maxdim=maxdim)
            assert got.shape == expected.shape and got.tobytes() == expected.tobytes()


@pytest.mark.parametrize("filtration", ["V", "T"])
def test_classes_born_at_the_lowest_values(filtration):
    for low in (-np.inf, -BIG):
        # A ring that enters first, around a hole filled at 0, the second one
        # beyond the first 4096 values in memory, in either order.
        ring = np.full((3, 3), low)
        ring[1, 1] = 0.0
        large = np.ones((70, 70))
        large[66:69, 66:69] = ring
        for arr in (ring, large, np.asfortranarray(ring), np.asfortranarray(large)):
            for threshold in (None, 1.0, -BIG):
                for embedded in (False, True):
                    full = _check(-arr if embedded else arr, filtration=filtration, embedded=embedded,
                                  threshold=threshold)
                    assert (low in full[:, 1]) == (low < (threshold or np.inf))
        torus = np.array([[low, low], [low, 1.0]])
        assert low in _check(torus, filtration=filtration, periodic=True, threshold=1.0)[:, 1]


@pytest.mark.parametrize("filtration", ["V", "T"])
def test_extreme_values(filtration):
    rng = np.random.default_rng(2026)
    for _ in range(120):
        shape = rng.integers(2, 4, size=rng.integers(2, 5))
        arr = rng.choice([-np.inf, -BIG, -1.0, 0.0, 1.0, BIG, np.inf], size=shape)
        _check(arr, filtration=filtration, embedded=bool(rng.integers(2)),
               periodic=[bool(p) for p in rng.integers(0, 2, size=arr.ndim)],
               threshold=[None, 0.5, -BIG][rng.integers(3)])
