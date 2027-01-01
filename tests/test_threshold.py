# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""A threshold truncates the filtration.

compute_ph(arr, threshold=t) must give the intervals of the computation
without a threshold that are born below t, with deaths at or above t replaced
by t and no destroyer.  test_cli_options.py compares the programs with Python.
"""

import numpy as np
import pytest

import cripser
from cripser import compute_ph
from helpers import BIG, intervals, locations, rows


# Embedded, +inf enters at -inf (before the frame at -DBL_MAX) and -inf never
# enters; without the embedding, the other way round.  Nothing is born below
# -inf, and only values at -inf below -DBL_MAX: the frame is not.  It used to
# enter under -inf (2D H_1 classes born at -inf dying at -DBL_MAX), and with
# top_dim and one axis that is not periodic, its class was reported at either.
@pytest.mark.parametrize("filtration", ["V", "T"])
@pytest.mark.parametrize("shape", [(40,), (4, 5), (41, 37), (6, 7, 5), (4, 5, 3, 4)],
                         ids=lambda shape: "x".join(map(str, shape)))
def test_threshold_truncates_the_filtration(filtration, shape):
    rng = np.random.default_rng(3)
    levels = rng.integers(0, 6, shape).astype(np.float64)
    infinite = rng.random(shape)
    infinite.flat[::4] = np.inf
    infinite.flat[2::5] = -np.inf
    d = len(shape)
    for periodic in {(False,) * d, (True,) + (False,) * (d - 1), (True,) * (d - 1) + (False,), (True,) * d}:
        for embedded in (False, True):
            for top_dim in (False, True):
                options = dict(filtration=filtration, embedded=embedded, top_dim=top_dim, periodic=periodic,
                               maxdim=d, inf_cutoff=False)
                sign = -1 if embedded else 1
                # Between two values, and at a value, which does not enter.
                for arr, thresholds in ((levels, (2.5 * sign, 3.0 * sign)), (infinite, (-np.inf, -BIG))):
                    full = compute_ph(arr, **options)
                    for t in thresholds:
                        expected = full[full[:, 1] < t].copy()
                        expected[expected[:, 2] >= t, 2] = t
                        table = compute_ph(arr, threshold=t, **options)
                        assert intervals(table) == intervals(expected), (options, t)
                        assert len(table) == 0 or t > -np.inf
                        # A class alive at the threshold has no destroyer; the others have one.
                        _, destroyer = locations(table)
                        assert np.all((destroyer == -1) == (table[:, 2:3] == t))


@pytest.mark.parametrize("filtration", ["V", "T"])
def test_threshold_equals_values_above_it_set_to_inf(filtration):
    # Cells at inf never enter either, so only the deaths of the classes alive
    # at the threshold differ: inf instead of t.  Locations included.
    for shape in ((300,), (64, 57), (17, 18, 19), (7, 6, 5, 8)):
        arr = cripser.datasets.gaussian_random_field(shape, seed=5)
        for q in (0.5, 0.1):
            t = float(np.quantile(arr, q))
            table = compute_ph(arr, filtration=filtration, threshold=t)
            masked = compute_ph(np.where(arr < t, arr, np.inf), filtration=filtration)
            masked[np.isinf(masked[:, 2]), 2] = t
            assert rows(table) == rows(masked)


def test_no_threshold():
    for shape in ((40, 31), (9, 8, 7)):
        arr = cripser.datasets.gaussian_random_field(shape, seed=2)
        for t in (None, np.inf, BIG):
            np.testing.assert_array_equal(compute_ph(arr, threshold=t), compute_ph(arr))
    with pytest.raises(ValueError, match="NaN"):
        compute_ph(np.zeros((3, 3)), threshold=np.nan)
