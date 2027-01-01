# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
import numpy as np
import pytest

import cripser

# Skip these tests gracefully when gudhi is not installed locally.
pytest.importorskip("gudhi", reason="GUDHI is required for cross-library comparisons")

from demo.compare import detailed  # noqa: E402
from helpers import FILTRATIONS  # noqa: E402


@pytest.mark.parametrize("filtration", FILTRATIONS)
def test_pairs_and_locations_match_gudhi(filtration):
    # With distinct values, both choose the same creators and destroyers.
    rng = np.random.default_rng(42)
    images = [rng.permutation(np.prod(shape)).reshape(shape) + 0.5
              for shape in [(10,), (10, 10), (5, 6), (10, 10, 10), (4, 5, 6), (5, 5, 5, 5)]]
    for ndim in range(1, 5):
        # The line has a finite pair born at the origin and an essential component born at index 2.
        image = np.arange(3.0, 3 + 3 * 2 ** (ndim - 1)).reshape((3,) + (2,) * (ndim - 1))
        image[(slice(None),) + (0,) * (ndim - 1)] = [1, 2, 0]
        images.append(image)
    for image in images:
        maxdim = image.ndim - 1
        expected = detailed._gudhi_pair_rows(image, filtration, maxdim)
        np.testing.assert_array_equal(detailed._ours_pair_rows(image, filtration, maxdim), expected)
        ph = cripser.compute_ph(image, filtration=filtration, maxdim=maxdim)
        for dim, diagram in enumerate(cripser.to_gudhi_diagrams(ph, maxdim=maxdim)):
            assert sorted(map(tuple, diagram)) == sorted(map(tuple, expected[expected[:, 0] == dim, 1:3]))
