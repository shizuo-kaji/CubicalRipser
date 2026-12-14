"""The threshold argument of the Python API truncates the filtration.

compute_ph(arr, threshold=t) must give the intervals of the unthresholded
computation that are born below t, with deaths at or above t replaced by t and
no destroyer, as the CLI --threshold does (tests/test_cli_threshold.py).
"""

import numpy as np
import pytest

import cripser
from cripser import compute_ph


def _pairs(table):
    return sorted(map(tuple, table[:, :3]))


def _rows(table):
    return sorted(map(tuple, table))


def _destroyer(table):
    return table[:, 3 + (table.shape[1] - 3) // 2:]


@pytest.mark.parametrize("filtration", ["V", "T"])
@pytest.mark.parametrize("embedded", [False, True])
@pytest.mark.parametrize("shape", [(40,), (12, 13), (41, 37), (6, 7, 5), (4, 5, 3, 4)])
@pytest.mark.parametrize("top_dim", [False, True])
def test_threshold_truncates_the_unthresholded_output(filtration, embedded, shape, top_dim):
    rng = np.random.default_rng(3)
    arr = rng.integers(0, 6, shape).astype(np.float64)
    kwargs = dict(filtration=filtration, embedded=embedded, top_dim=top_dim, maxdim=arr.ndim - 1)
    full = compute_ph(arr, **kwargs)
    # Between two values, and at a value, which does not enter.
    for t in (2.5, 3.0):
        if embedded:
            t = -t
        expected = full[full[:, 1] < t].copy()
        expected[expected[:, 2] >= t, 2] = t
        table = compute_ph(arr, threshold=t, **kwargs)
        assert _pairs(table) == _pairs(expected), t

        # Classes alive at the threshold have no destroyer; the others die below it.
        destroyer = _destroyer(table)
        alive = table[:, 2] == t
        assert np.all(destroyer[alive] == -1)
        assert np.all(destroyer[~alive] >= 0)
        assert np.all(table[:, 2] <= t)


@pytest.mark.parametrize("filtration", ["V", "T"])
@pytest.mark.parametrize("shape", [(300,), (64, 57), (17, 18, 19), (7, 6, 5, 8)])
@pytest.mark.parametrize("q", [0.5, 0.1])
def test_threshold_equals_values_above_it_set_to_inf(filtration, shape, q):
    # Cells at inf never enter either, so only the deaths of the classes alive
    # at the threshold differ: inf instead of t.  Locations included.
    arr = cripser.datasets.gaussian_random_field(shape, seed=5)
    t = float(np.quantile(arr, q))
    table = compute_ph(arr, filtration=filtration, threshold=t)
    masked = compute_ph(np.where(arr < t, arr, np.inf), filtration=filtration)
    masked[np.isinf(masked[:, 2]), 2] = t
    assert _rows(table) == _rows(masked)


@pytest.mark.parametrize("filtration", ["V", "T"])
@pytest.mark.parametrize("shape", [(40, 31), (9, 8, 7)])
def test_no_threshold(filtration, shape):
    arr = cripser.datasets.gaussian_random_field(shape, seed=2)
    ref = compute_ph(arr, filtration=filtration)
    for t in (None, np.inf, np.finfo(np.float64).max):
        assert _rows(compute_ph(arr, filtration=filtration, threshold=t)) == _rows(ref)


def test_nan_threshold_is_rejected():
    with pytest.raises(ValueError):
        compute_ph(np.zeros((3, 3)), threshold=np.nan)


def _periodic(name, ndim):
    return {"none": False, "all": True, "first": [True] + [False] * (ndim - 1),
            "all_but_last": [True] * (ndim - 1) + [False]}[name]


def _with_infinities(shape, seed):
    # Embedded, +inf enters at -inf (before the frame at -DBL_MAX) and -inf
    # never enters; without the embedding, the other way round.
    arr = np.random.default_rng(seed).random(shape)
    arr.flat[::4] = np.inf
    arr.flat[2::5] = -np.inf
    return arr


# Each periodic setting once per shape: on 1D input "first" is "all" and
# "all_but_last" is "none", on 2D input "first" is "all_but_last".
_BOTTOM_CASES = [
    (shape, periodic)
    for shape in [(9,), (4, 5), (6, 7), (4, 5, 3), (3, 4, 3, 3)]
    for periodic in ["none", "first", "all_but_last", "all"]
    if not (len(shape) == 1 and periodic in ("first", "all_but_last"))
    and not (len(shape) == 2 and periodic == "all_but_last")
]


@pytest.mark.parametrize("filtration", ["V", "T"])
@pytest.mark.parametrize("embedded", [False, True])
@pytest.mark.parametrize("shape, periodic", _BOTTOM_CASES)
@pytest.mark.parametrize("top_dim", [False, True])
def test_threshold_at_the_bottom_truncates_the_unthresholded_output(
    filtration, embedded, shape, periodic, top_dim
):
    # Nothing is born below -inf, and only values at -inf below -DBL_MAX: the
    # embedding's frame, at -DBL_MAX, is not.  It used to enter under -inf
    # (2D H_1 classes born at -inf dying at -DBL_MAX), and with top_dim and
    # one axis that is not periodic, its class was reported at either.
    arr = _with_infinities(shape, seed=1)
    kwargs = dict(filtration=filtration, embedded=embedded, top_dim=top_dim,
                  periodic=_periodic(periodic, arr.ndim), maxdim=arr.ndim, inf_cutoff=False)
    full = compute_ph(arr, **kwargs)
    for t in (-np.inf, -np.finfo(np.float64).max):
        expected = full[full[:, 1] < t].copy()
        expected[expected[:, 2] >= t, 2] = t
        table = compute_ph(arr, threshold=t, **kwargs)
        assert _pairs(table) == _pairs(expected), t
        if t == -np.inf:
            assert len(table) == 0


@pytest.mark.parametrize("filtration", ["V", "T"])
def test_embedded_minus_inf_threshold_with_representatives(filtration):
    # The pairs born at -inf used to make the reduction fail ("did not
    # reproduce a persistence interval").
    arr = np.random.default_rng(0).random((4, 5))
    pairs, cycles = compute_ph(arr, filtration=filtration, embedded=True, maxdim=1,
                               threshold=-np.inf, representatives=True)
    assert len(pairs) == 0 and len(cycles) == 0


def test_low_level_binding_reports_the_threshold_as_death():
    arr = np.full((3, 2), 9.0)
    arr[0] = 1.0
    arr[2] = 2.0
    table = cripser.computePH(arr, maxdim=0, threshold=5.0)
    assert _pairs(table) == [(0, 1, 5), (0, 2, 5)]
    assert np.all(table[:, 6:9] == -1)


@pytest.mark.parametrize("filtration", ["V", "T"])
@pytest.mark.parametrize("shape", [(12, 13), (6, 7, 5)])
def test_threshold_with_representatives(filtration, shape):
    rng = np.random.default_rng(4)
    arr = rng.integers(0, 6, shape).astype(np.float64)
    table = compute_ph(arr, filtration=filtration, threshold=3.0)
    pairs, cycles = compute_ph(arr, filtration=filtration, threshold=3.0, representatives=True)
    assert np.array_equal(pairs, table)
    assert len(cycles) == len(pairs)


@pytest.mark.parametrize("filtration", ["V", "T"])
@pytest.mark.parametrize("shape", [(30, 23), (9, 8, 7)])
def test_threshold_with_fortran_order(filtration, shape):
    arr = cripser.datasets.gaussian_random_field(shape, seed=6)
    t = float(np.quantile(arr, 0.3))
    c = compute_ph(np.ascontiguousarray(arr), filtration=filtration, threshold=t)
    f = compute_ph(np.asfortranarray(arr), filtration=filtration, threshold=t)
    assert _rows(c) == _rows(f)
