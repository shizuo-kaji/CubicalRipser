# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""Exercise threaded C++ routines unavailable through the CLI under ThreadSanitizer."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cripser


def check_threads(function, *args):
    one = function(*args, n_threads=1)
    four = function(*args, n_threads=4)
    np.testing.assert_array_equal(four, one, err_msg=function.__name__)


def image_factors(births, lifetimes, centers, n_threads):
    factors = np.empty((2, len(births), len(centers)))
    cripser._cripser.persistenceImageFactors(
        births, lifetimes, centers, centers, 0.1, 1.0, *factors, n_threads=n_threads)
    return factors


def main():
    rng = np.random.default_rng(16)
    image = rng.random((512, 512))
    check_threads(cripser.euler_curve, image)

    # Enough work for four workers on a single mask or across a batch.
    mask = (image > 0.5).astype(np.uint8)
    for shape in [(mask.size,), mask.shape, (64, 64, 64)]:
        check_threads(cripser.betti_numbers, mask.reshape(shape))
    check_threads(cripser._cripser.bettiNumbers, mask.reshape(4, 256, 256), 2)

    # Landscape candidates split by row, image factors by rows times total bins.
    dims = np.zeros(1 << 17)
    births, lifetimes = rng.random((2, len(dims)))
    centers = np.linspace(0, 1, 32)
    check_threads(cripser._cripser.landscapeCandidates, dims, births, births + lifetimes,
                  0, np.inf, centers, 2)
    check_threads(image_factors, births[:4096], lifetimes[:4096], centers)

    # In 4D the H2 cycles also use a parallel reconstruction after reduction.
    for shape in [(42, 42, 42), (12, 12, 12, 12)]:
        volume = rng.integers(4, size=shape).astype(np.float64)
        pairs, cycles = cripser.compute_ph(volume, representatives="array", n_threads=1)
        other, other_cycles = cripser.compute_ph(volume, representatives="array", n_threads=4)
        assert pairs.shape == other.shape and pairs.tobytes() == other.tobytes(), shape
        assert len(cycles) == len(other_cycles) >= 4 * 256  # 256 rows per worker
        if len(shape) == 4:
            assert np.count_nonzero(pairs[:, 0] == 2) >= 4 * 16
        for row, (expected, got) in enumerate(zip(cycles, other_cycles)):
            assert np.array_equal(got, expected), f"{shape}, representative at row {row}"


if __name__ == "__main__":
    main()
