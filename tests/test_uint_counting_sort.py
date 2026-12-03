import numpy as np
import pytest

import cripser


def _sample_grid(dtype):
    return np.array(
        [
            [0, 7, 7, 1, 1],
            [2, 7, 3, 3, 1],
            [2, 5, 5, 3, 4],
            [6, 6, 5, 4, 4],
        ],
        dtype=dtype,
    )


@pytest.mark.parametrize("dtype, scale", [(np.uint8, 1), (np.uint16, 257)])
def test_counting_sort_matches_radix_sort(compute_ph_raw, dtype, scale):
    arr = _sample_grid(dtype) * dtype(scale)
    counted = compute_ph_raw(arr, maxdim=1)

    # Integral float64 keys still take counting sort. A half-unit shift
    # forces radix sort while preserving all ties and coordinates.
    shifted = compute_ph_raw(arr.astype(np.float64) + 0.5, maxdim=1)
    shifted[:, 1] -= 0.5
    finite_death = shifted[:, 2] < np.finfo(np.float64).max
    shifted[finite_death, 2] -= 0.5
    np.testing.assert_array_equal(counted, shifted)


@pytest.mark.parametrize("filtration", ["V", "T"])
@pytest.mark.parametrize("dtype, scale", [(np.uint8, 1), (np.uint16, 257)])
def test_compute_ph_accepts_unsigned_input(filtration, dtype, scale):
    arr = _sample_grid(dtype) * dtype(scale)
    np.testing.assert_array_equal(
        cripser.compute_ph(arr, maxdim=1, filtration=filtration),
        cripser.compute_ph(arr.astype(np.float64), maxdim=1, filtration=filtration),
    )
