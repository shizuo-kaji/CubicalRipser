import numpy as np
import pytest

import cripser

def test_alexander(dim=4):
    rng = np.random.default_rng(0)
    img = rng.random((10, )*dim)

    pdt = cripser.compute_ph(img, filtration="T", maxdim=dim-1)
    pdt_reduced = pdt[np.abs(pdt[:, 1:3]).max(axis=1) < 999999]
    pdt_reduced = pdt_reduced[np.lexsort((pdt_reduced[:, 0], pdt_reduced[:, 2], pdt_reduced[:, 1]))]

    pdt2 = cripser.compute_ph(img, embedded=True, maxdim=dim-1)
    pdt2_reduced = pdt2[np.abs(pdt2[:, 1:3]).max(axis=1) < 999999]
    pdt2_reduced = pdt2_reduced[np.lexsort((pdt2_reduced[:, 0], pdt2_reduced[:, 1], pdt2_reduced[:, 2]))[::-1]]

    counts1 = [np.sum(pdt_reduced[:, 0] == i) for i in range(dim)]
    counts2 = [np.sum(pdt2_reduced[:, 0] == i) for i in range(dim)]
    assert counts1 == counts2[::-1], f"Betti numbers not reversed: {counts1} vs {counts2}"

    p1 = [pdt_reduced[pdt_reduced[:, 0] == i, 1:3] for i in range(dim)]
    p2 = [pdt2_reduced[pdt2_reduced[:, 0] == i, 1:3] for i in range(dim)]

    for i in range(dim):
        assert np.allclose(p1[i], -p2[dim-1-i][:, [1, 0]]), f"PH{i} vs PH{dim-1-i} duality failed"


DBL_MAX = np.finfo(np.float64).max


def _rows(table):
    """The rows of a table in lexicographic order."""
    table = np.asarray(table, dtype=np.float64)
    return table[np.lexsort(table.T[::-1])]


# A 1D input is embedded in the line (d = 1), not in a strip of the plane:
# -DBL_MAX at both ends.  The ends are two components born at -DBL_MAX; they
# meet when the last pixel enters, at -min.
def test_embedded_1d_example():
    arr = np.array([0.3, 0.9, 0.1, 0.7, 0.2, 0.8])
    expected = [
        [0, -0.9, -0.3, 1, 0, 0, 0, 0, 0],
        [0, -0.7, -0.2, 3, 0, 0, 4, 0, 0],
        [0, -DBL_MAX, -0.1, -1, -1, -1, 2, 0, 0],
        [0, -DBL_MAX, np.inf, -1, -1, -1, -1, -1, -1],
    ]
    for filtration in "VT":
        pairs = cripser.compute_ph(arr, filtration=filtration, embedded=True)
        np.testing.assert_array_equal(pairs, expected)


@pytest.mark.parametrize("filtration", ["V", "T"])
@pytest.mark.parametrize("threshold", [None, -0.5, 0.5])
def test_embedded_1d_input_is_the_padded_line(filtration, threshold):
    arr = np.random.default_rng(1).random(40)
    kwargs = {} if threshold is None else {"threshold": threshold}
    pairs = cripser.compute_ph(arr, filtration=filtration, embedded=True, **kwargs)
    padded = cripser.compute_ph(
        np.r_[-DBL_MAX, -arr, -DBL_MAX], filtration=filtration, **kwargs)
    # The same table, with locations in the padding at -1.
    for column in (3, 6):
        x = padded[:, column]
        outside = (x <= 0) | (x == len(arr) + 1)
        padded[:, column] = np.where(outside, -1, x - 1)
        padded[outside, column + 1 : column + 3] = -1
    np.testing.assert_array_equal(pairs, padded)


# d = 1, so H_0 corresponds to H_0.  Every interval (b, d) of one
# construction, including the class that never dies, is an interval (-d, -b)
# of the other construction embedded, which has one class more: the
# component of the outside that never dies.
@pytest.mark.parametrize("filtration", ["V", "T"])
def test_alexander_1d(filtration):
    arr = np.random.default_rng(2).random(50)
    other = "T" if filtration == "V" else "V"
    pairs = cripser.compute_ph(arr, filtration=filtration)
    dual = cripser.compute_ph(arr, filtration=other, embedded=True)
    assert np.all(pairs[:, 0] == 0) and np.all(dual[:, 0] == 0)

    mapped = np.c_[-pairs[:, 2], -pairs[:, 1]]
    mapped[np.isinf(mapped[:, 0]), 0] = -DBL_MAX
    mapped = np.r_[mapped, [[-DBL_MAX, np.inf]]]
    np.testing.assert_array_equal(_rows(mapped), _rows(dual[:, 1:3]))


# On the circle the embedding pads nothing and only negates the input.  The
# finite intervals correspond; the classes that never die are born at -max
# (H_0) and at -min (H_1).
@pytest.mark.parametrize("filtration", ["V", "T"])
def test_alexander_1d_periodic(filtration):
    arr = np.random.default_rng(3).random(50)
    other = "T" if filtration == "V" else "V"
    pairs = cripser.compute_ph(arr, filtration=filtration, periodic=True, maxdim=1)
    dual = cripser.compute_ph(arr, filtration=other, embedded=True, periodic=True, maxdim=1)
    np.testing.assert_array_equal(
        dual, cripser.compute_ph(-arr, filtration=other, periodic=True, maxdim=1))

    finite = pairs[np.isfinite(pairs[:, 2])]
    finite_dual = dual[np.isfinite(dual[:, 2])]
    assert np.all(finite[:, 0] == 0) and np.all(finite_dual[:, 0] == 0)
    np.testing.assert_array_equal(
        _rows(np.c_[-finite[:, 2], -finite[:, 1]]), _rows(finite_dual[:, 1:3]))
    essential = dual[~np.isfinite(dual[:, 2])]
    np.testing.assert_array_equal(
        _rows(essential[:, :2]), [[0, -arr.max()], [1, -arr.min()]])


# A 2D input one pixel wide is still padded across: a strip in the plane,
# with the 2D duality, H_0 <-> H_1.  The strip's H_1 is the line's H_0.
@pytest.mark.parametrize("filtration", ["V", "T"])
@pytest.mark.parametrize("shape", [(30, 1), (1, 30)])
def test_embedded_strip_of_a_1d_signal(filtration, shape):
    arr = np.random.default_rng(4).random(30)
    other = "T" if filtration == "V" else "V"
    pairs = cripser.compute_ph(arr, filtration=filtration)
    strip = cripser.compute_ph(arr.reshape(shape), filtration=other, embedded=True, maxdim=1)
    np.testing.assert_array_equal(strip[strip[:, 0] == 0, 1:3], [[-DBL_MAX, np.inf]])

    mapped = np.c_[-pairs[:, 2], -pairs[:, 1]]
    mapped[np.isinf(mapped[:, 0]), 0] = -DBL_MAX
    np.testing.assert_array_equal(_rows(mapped), _rows(strip[strip[:, 0] == 1, 1:3]))
