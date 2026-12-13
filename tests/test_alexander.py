import numpy as np
import pytest

import cripser

BIG = np.finfo(np.float64).max


@pytest.mark.parametrize("dim", [1, 2, 3, 4])
def test_alexander(dim):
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


def _explicit_embedding(arr, filtration, periodic, **options):
    """The plain computation of -arr with the layer at -DBL_MAX that embedded
    adds: on x, on y unless the input is 1D, and on the other axes of length
    more than 1, except periodic axes.  Locations are mapped back to arr, with
    -1 on every axis outside it."""
    d = arr.ndim
    pad = [0 if periodic or not (a < 2 or arr.shape[a] > 1) else 1 for a in range(d)]
    padded = np.pad(-arr, [(p, p) for p in pad], constant_values=-BIG)
    pairs = cripser.compute_ph(padded, filtration=filtration, periodic=periodic,
                               maxdim=3, **options)
    k = 4 if d == 4 else 3
    for first in (3, 3 + k):
        loc = pairs[:, first:first + d] - pad
        outside = np.any((loc < 0) | (loc >= arr.shape), axis=1)
        pairs[:, first:first + d] = loc
        pairs[outside, first:first + k] = -1
    return pairs


def _rows(pairs):
    return sorted(map(tuple, pairs))


# embedded=True computes -arr with a layer at -DBL_MAX around it.  1D input
# used to get that layer on the y axis too, which it does not have, so its
# output was [0, -DBL_MAX, inf] whatever the values.
@pytest.mark.parametrize("filtration", ["V", "T"])
@pytest.mark.parametrize("shape", [(9,), (2,), (1,), (6, 7), (1, 8), (8, 1), (5, 6, 4),
                                   (5, 6, 1), (3, 4, 3, 3)])
@pytest.mark.parametrize("threshold", [None, -0.3])
@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("order", ["C", "F"])
def test_embedded_is_the_negated_input_in_a_layer_at_minus_infinity(
        filtration, shape, threshold, periodic, order):
    if periodic and min(shape) < 2:
        pytest.skip("a periodic axis needs length at least 2")
    arr = np.asarray(np.random.default_rng(len(shape) + sum(shape)).random(shape), order=order)
    options = {} if threshold is None else {"threshold": threshold}
    embedded = cripser.compute_ph(arr, filtration=filtration, embedded=True,
                                  periodic=periodic, maxdim=3, **options)
    expected = _explicit_embedding(arr, filtration, periodic, **options)
    assert _rows(embedded) == _rows(expected)


@pytest.mark.parametrize("filtration", ["V", "T"])
def test_embedded_1d_pairs(filtration):
    # -a = [-3, -1, -2, -0.5, -4] between two ends at -DBL_MAX: the component
    # born at -2 dies at -1, the two ends meet at -0.5, and one of them never
    # dies.  By the duality, these are the pairs (1, 2) and (0.5, inf) of a.
    a = np.array([3.0, 1.0, 2.0, 0.5, 4.0])
    pairs = cripser.compute_ph(a, filtration=filtration, embedded=True)
    assert _rows(pairs[:, :3]) == [(0.0, -BIG, -0.5), (0.0, -BIG, np.inf), (0.0, -2.0, -1.0)]
    pairs, cycles = cripser.compute_ph(a, filtration=filtration, embedded=True,
                                       representatives=True)
    assert _rows(pairs[:, :3]) == [(0.0, -BIG, -0.5), (0.0, -BIG, np.inf), (0.0, -2.0, -1.0)]
