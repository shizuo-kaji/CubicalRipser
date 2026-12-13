"""Alexander duality for 1D input, the strip in the plane, and the circle.

Kept apart from test_alexander.py, whose helpers it uses.
"""

import numpy as np
import pytest

import cripser
from test_alexander import BIG, _explicit_embedding, _rows


# d = 1, so H_0 corresponds to H_0 for every interval: (b, d) of one
# construction, including the class that never dies, (min, inf), is (-d, -b)
# of the other construction embedded, with -inf as -DBL_MAX.  The embedded
# input has one class more: the end of the line that never dies.
@pytest.mark.parametrize("filtration", ["V", "T"])
def test_alexander_1d_with_the_class_that_never_dies(filtration):
    arr = np.random.default_rng(2).random(50)
    other = "T" if filtration == "V" else "V"
    pairs = cripser.compute_ph(arr, filtration=filtration)
    dual = cripser.compute_ph(arr, filtration=other, embedded=True)
    assert np.all(pairs[:, 0] == 0) and np.all(dual[:, 0] == 0)

    mapped = np.c_[-pairs[:, 2], -pairs[:, 1]]
    mapped[np.isinf(mapped[:, 0]), 0] = -BIG
    assert _rows(np.r_[mapped, [[-BIG, np.inf]]]) == _rows(dual[:, 1:3])


# On the circle the embedding pads nothing: embedded is the plain computation
# of -arr.  The finite intervals correspond; the classes that never die are
# born at -max (H_0) and at -min (H_1).
@pytest.mark.parametrize("filtration", ["V", "T"])
def test_alexander_1d_periodic(filtration):
    arr = np.random.default_rng(3).random(50)
    other = "T" if filtration == "V" else "V"
    pairs = cripser.compute_ph(arr, filtration=filtration, periodic=True, maxdim=1)
    dual = cripser.compute_ph(arr, filtration=other, embedded=True, periodic=True, maxdim=3)
    assert _rows(dual) == _rows(_explicit_embedding(arr, other, True))

    finite = pairs[np.isfinite(pairs[:, 2])]
    finite_dual = dual[np.isfinite(dual[:, 2])]
    assert np.all(finite[:, 0] == 0) and np.all(finite_dual[:, 0] == 0)
    assert _rows(np.c_[-finite[:, 2], -finite[:, 1]]) == _rows(finite_dual[:, 1:3])
    essential = dual[~np.isfinite(dual[:, 2])]
    assert _rows(essential[:, :2]) == [(0.0, -arr.max()), (1.0, -arr.min())]


# A 2D input one pixel wide is still padded across: a strip in the plane,
# with the 2D duality, H_0 <-> H_1.  The strip's H_1 is the line's H_0.
@pytest.mark.parametrize("filtration", ["V", "T"])
@pytest.mark.parametrize("shape", [(30, 1), (1, 30)])
def test_embedded_strip_of_a_1d_signal(filtration, shape):
    arr = np.random.default_rng(4).random(30)
    other = "T" if filtration == "V" else "V"
    pairs = cripser.compute_ph(arr, filtration=filtration)
    strip = cripser.compute_ph(arr.reshape(shape), filtration=other, embedded=True, maxdim=1)
    assert _rows(strip[strip[:, 0] == 0, 1:3]) == [(-BIG, np.inf)]

    mapped = np.c_[-pairs[:, 2], -pairs[:, 1]]
    mapped[np.isinf(mapped[:, 0]), 0] = -BIG
    assert _rows(mapped) == _rows(strip[strip[:, 0] == 1, 1:3])
