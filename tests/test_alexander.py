# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""Alexander duality between the constructions, and the embedding behind it."""

import numpy as np
import pytest

import cripser
from helpers import BIG, intervals, periodic_axes, rows


@pytest.mark.parametrize("filtration", ["V", "T"])
def test_alexander(filtration):
    # The finite intervals of one construction in dimension k are those of the
    # other construction, embedded, in dimension d - 1 - k, with (birth, death)
    # mapped to (-death, -birth).  The embedding pads the axes that are not
    # periodic, with a frame at -DBL_MAX.
    rng = np.random.default_rng(15)
    other = "T" if filtration == "V" else "V"
    for shape in ((50,), (1, 30), (30, 1), (6, 7), (2, 5), (5, 4, 6), (8, 8, 8), (3, 3, 2, 3), (5, 5, 5, 5)):
        d = len(shape)
        for periodic in periodic_axes(shape):
            for levels in (0, 4):
                arr = rng.integers(levels, size=shape) / levels if levels else rng.random(shape)
                primal = cripser.compute_ph(arr, filtration=filtration, maxdim=d, periodic=periodic)
                dual = cripser.compute_ph(arr, filtration=other, maxdim=d, periodic=periodic, embedded=True)
                finite = primal[np.isfinite(primal[:, 2])]
                expected = np.c_[d - 1 - finite[:, 0], -finite[:, 2], -finite[:, 1]]
                framed = dual[:, 1] == -BIG
                assert rows(expected) == intervals(dual[np.isfinite(dual[:, 2]) & ~framed]), (shape, periodic)
                if not any(periodic):
                    # The frame never dies, and the class (min, inf) of the
                    # input is the sphere around it.
                    assert intervals(dual[framed]) == sorted([(0, -BIG, np.inf), (d - 1, -BIG, -arr.min())])


def _explicit_embedding(arr, filtration, periodic, threshold):
    """The plain computation of -arr with the layer at -DBL_MAX that embedded
    adds: on x, on y unless the input is 1D, and on the other axes of length
    more than 1, except periodic axes.  Locations are mapped back to arr, with
    -1 on every axis outside it."""
    d = arr.ndim
    pad = [0 if periodic or not (a < 2 or arr.shape[a] > 1) else 1 for a in range(d)]
    padded = np.pad(-arr, [(p, p) for p in pad], constant_values=-BIG)
    pairs = cripser.compute_ph(padded, filtration=filtration, periodic=periodic, threshold=threshold, maxdim=3)
    k = 4 if d == 4 else 3
    for first in (3, 3 + k):
        loc = pairs[:, first:first + d] - pad
        outside = np.any((loc < 0) | (loc >= arr.shape), axis=1)
        pairs[:, first:first + d] = loc
        pairs[outside, first:first + k] = -1
    return pairs


# 1D input used to get the layer on the y axis too, which it does not have, so
# its output was [0, -DBL_MAX, inf] whatever the values.
@pytest.mark.parametrize("filtration", ["V", "T"])
def test_embedded_is_the_negated_input_in_a_layer_at_minus_infinity(filtration):
    for shape in ((9,), (2,), (1,), (6, 7), (1, 8), (8, 1), (5, 6, 4), (5, 6, 1), (3, 4, 3, 3)):
        arr = np.random.default_rng(len(shape) + sum(shape)).random(shape)
        for periodic in (False, True) if min(shape) > 1 else (False,):
            for threshold in (None, -0.3):
                expected = _explicit_embedding(arr, filtration, periodic, threshold)
                for order in "CF":
                    embedded = cripser.compute_ph(np.asarray(arr, order=order), filtration=filtration,
                                                  embedded=True, periodic=periodic, threshold=threshold, maxdim=3)
                    assert rows(embedded) == rows(expected), (shape, periodic, threshold, order)
    # -a = [-3, -1, -2, -0.5, -4] between two ends at -DBL_MAX: the component
    # born at -2 dies at -1, the two ends meet at -0.5, and one of them never
    # dies.  By the duality, these are the pairs (1, 2) and (0.5, inf) of a.
    pairs = cripser.compute_ph(np.array([3.0, 1.0, 2.0, 0.5, 4.0]), filtration=filtration, embedded=True)
    assert intervals(pairs) == [(0, -BIG, -0.5), (0, -BIG, np.inf), (0, -2, -1)]
