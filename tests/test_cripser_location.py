# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""The voxels given with each pair hold its birth and its death."""

import numpy as np
import pytest

from cripser import compute_ph, datasets
from helpers import BIG, locations


@pytest.mark.parametrize("filtration", ["V", "T"])
@pytest.mark.parametrize("shape", [(30,), (12, 13), (2, 6), (7, 8, 9), (4, 5, 5, 6)],
                         ids=lambda shape: "x".join(map(str, shape)))
def test_locations_hold_the_birth_and_the_death(filtration, shape):
    d = len(shape)
    for periodic in {(False,) * d, (True,) + (False,) * (d - 1), (True,) * d}:
        for embedded in (False, True):
            for top_dim in (False, True):
                for levels in (None, 4):
                    arr = datasets.uniform_noise(shape, levels=levels, seed=4)
                    table = compute_ph(arr, filtration=filtration, maxdim=d, periodic=periodic,
                                       embedded=embedded, top_dim=top_dim)
                    # A class that never dies has no destroyer, one born in the
                    # embedding's frame, at -DBL_MAX, has no creator.
                    for value, voxels, none in zip(table[:, 1:3].T, locations(table), (-BIG, np.inf)):
                        inside = value != none
                        assert np.all(voxels[~inside] == -1)
                        assert np.all(voxels[inside, d:] == 0)
                        at = voxels[inside, :d]
                        assert np.all((at >= 0) & (at < shape))
                        np.testing.assert_array_equal(-arr[tuple(at.T)] if embedded else arr[tuple(at.T)],
                                                      value[inside])
