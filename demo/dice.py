# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""Compare three probability maps with the same Dice score at 0.50."""

import numpy as np
import cripser

target = np.zeros((7, 7), dtype=bool)
target[1:6, 1:6] = True

for pixel, value in [((1, 3), 0.05), ((3, 3), 0.49), ((3, 3), 0.05)]:
    p = np.where(target, 0.95, 0.05)
    p[pixel] = value
    mask = p >= 0.50
    dice = 2 * (mask & target).sum() / (mask.sum() + target.sum())

    # High probabilities enter first. Use hundredths as in the slider.
    ph = cripser.compute_ph((1 - p).round(2), filtration="T", maxdim=1)
    holes = ph[(ph[:, 0] == 1) & np.isfinite(ph[:, 2])]
    print(f"{pixel}  p={value:.2f}  Dice={dice:.4f}")
    if not len(holes):
        print("  No hole")
    for row in holes:
        birth, death = row[1:3]
        i, j = row[6:8].astype(int)
        print(f"  H1 [{birth:.2f}, {death:.2f})  "
              f"lifetime {death - birth:.2f}  filled at ({i}, {j})")
