# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""Exercise the installed wheel with only its runtime dependencies."""

from itertools import product

import numpy as np

import cripser


def test_wheel_constructions():
    # The diagonal minima are connected at birth only in the T-construction.
    # The extra column also makes a C/Fortran layout mix-up change the barcode.
    for order, dtype in product(("C", "F"), (np.float32, np.float64)):
        image = np.array([[0, 1, 1], [1, 0, 1]], dtype=dtype, order=order)
        for filtration, deaths in (("V", [1, np.inf]), ("T", [np.inf])):
            table = cripser.compute_ph(image, filtration=filtration)
            expected = [[0, 0, death] for death in deaths]
            np.testing.assert_array_equal(table[:, :3], expected, err_msg=f"{filtration}, order={order}, dtype={dtype}")


if __name__ == "__main__":
    test_wheel_constructions()
