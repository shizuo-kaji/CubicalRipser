/* SPDX-License-Identifier: LGPL-3.0-or-later
 * This file is part of CubicalRipser.
 * See LICENSE and COPYING in the project root for full license terms.
 */
/*
 * Homology cycles over F_2 for the classes of a grid, on request.
 *
 * The computation of the pairs reduces coboundaries, which gives no homology
 * cycles.  This module is separate from it, so that it costs nothing unless
 * cycles are requested.
 */

#pragma once

#include <cstdint>
#include <vector>

#include "config.h"
#include "cube.h"

class DenseCubicalGrids;

struct CycleRepresentative {
  uint8_t dim;
  double birth;
  double death;
  std::vector<Cube> cells;
};

// A cycle for every class through config.maxdim: first those that die, by the
// cell that ends them, then the others by the cell that creates them, in the
// order of the filtration.  The cells of a cycle are in that order too, so
// the last one creates the class.
std::vector<CycleRepresentative>
compute_homology_representatives(DenseCubicalGrids *dcg,
                                 const Config &config);
