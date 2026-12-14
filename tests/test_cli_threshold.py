"""The CLI threshold truncates the filtration.

Computing with --threshold t must give the intervals of the unthresholded
computation that are born below t, with deaths at or above t replaced by t and
no destroyer.  The tests need the CLI programs.
"""

import numpy as np
import pytest


def _pairs(table):
    return sorted(map(tuple, table[:, :3]))


@pytest.mark.parametrize("filtration", ["V", "T"])
@pytest.mark.parametrize("shape", [(3, 2), (3, 2, 2)])
def test_every_component_below_the_threshold_is_reported(run_cli, filtration, shape):
    # Two components, born at 1 and 2, separated by values above the threshold.
    arr = np.full(shape, 9.0)
    arr[0] = 1.0
    arr[2] = 2.0
    table = run_cli(arr, filtration, "--threshold", "5", "--maxdim", "0")
    assert _pairs(table) == [(0, 1, 5), (0, 2, 5)]
    assert np.all(table[:, 6:9] == -1)  # neither dies


@pytest.mark.parametrize("filtration", ["V", "T"])
# test_threshold.py checks every combination through Python.
@pytest.mark.parametrize("shape, embedded, top_dim", [
    ((12, 13), False, False), ((6, 7, 5), True, False), ((6, 7, 5), False, True),
    ((12, 13), True, True),
])
def test_threshold_truncates_the_unthresholded_output(
    run_cli, filtration, embedded, shape, top_dim
):
    rng = np.random.default_rng(3)
    arr = rng.integers(0, 6, shape).astype(np.float64)
    d = arr.ndim
    options = ["--top_dim"] if top_dim else ["--maxdim", str(d - 1)]
    if embedded:
        options.append("--embedded")
    t = -2.5 if embedded else 2.5

    full = run_cli(arr, filtration, *options)
    expected = full[full[:, 1] < t].copy()
    expected[expected[:, 2] >= t, 2] = t
    table = run_cli(arr, filtration, *options, "--threshold", str(t))
    assert _pairs(table) == _pairs(expected)

    # Classes alive at the threshold have no destroyer; the others die below it.
    destroyer = table[:, 6:9]
    alive = table[:, 2] == t
    assert np.all(destroyer[alive] == -1)
    assert np.all(destroyer[~alive] >= 0)
    assert np.all(table[:, 2] <= t)


@pytest.mark.parametrize("filtration", ["V", "T"])
@pytest.mark.parametrize("shape", [(4, 5), (4, 5, 3)])
# test_threshold.py checks the other options through Python.
@pytest.mark.parametrize("options", [["--embedded"], ["--embedded", "--top_dim"]])
def test_nothing_is_born_below_minus_inf(run_cli, filtration, shape, options):
    # The embedding's frame, at -DBL_MAX, is above the threshold too.
    arr = np.random.default_rng(0).random(shape)
    assert len(run_cli(arr, filtration, *options, "--threshold", "-inf")) == 0
