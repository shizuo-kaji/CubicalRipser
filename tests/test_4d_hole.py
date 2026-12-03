import numpy as np
import pytest

import cripser


@pytest.mark.parametrize("filtration", ["V", "T"])
def test_4d_sphere_ph(filtration):
    arr = np.where(cripser.datasets.sphere((5,) * 4) <= 0.85, 0.0, 1.0)
    ph = cripser.compute_ph(arr, maxdim=3, filtration=filtration)
    assert ph.ndim == 2 and ph.shape[1] == 11
    essential = ph[(ph[:, 0] == 0) & np.isinf(ph[:, 2])]
    np.testing.assert_array_equal(essential[:, 1], [0.0])
    np.testing.assert_array_equal(ph[ph[:, 0] == 3, 1:3], [[0.0, 1.0]])
