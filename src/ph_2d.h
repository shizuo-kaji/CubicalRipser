/* SPDX-License-Identifier: LGPL-3.0-or-later
 * This file is part of CubicalRipser.
 * See LICENSE and COPYING in the project root for full license terms.
 */
/* ph_2d.h
 *
 * Specialized fast path for effectively 1-D / 2-D persistent homology.
 *
 *  In 2-D, H_1 is computed via the dual union-find using Alexander duality on
 *  S^2, or with periodic axes on the cylinder or torus they form (on the torus
 *  with the class of H_2 as well). In 1-D, the same code provides a dedicated
 *  H_0-only fast path.
 */
#pragma once

#include <vector>

#include "config.h"
#include "dense_cubical_grids.h"
#include "write_pairs.h"

// Compute H_0 (and in 2-D the higher dimensions) directly from a loaded
// DenseCubicalGrids.
//
// Preconditions: dcg->takes2dPath(); every value is at most the threshold,
// and cells at the threshold never enter (gridFromArray clamps the input and
// the embedded frame).
void compute_PH_2d(DenseCubicalGrids* dcg,
                   std::vector<WritePairs>& writepairs,
                   const Config& config);
