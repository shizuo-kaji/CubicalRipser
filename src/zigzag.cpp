/* SPDX-License-Identifier: LGPL-3.0-or-later
 * This file is part of CubicalRipser.
 * See LICENSE and COPYING in the project root for full license terms.
 */
/* Zigzag persistence of mask sequences (FastZigzag over cell runs). */

#include "zigzag.h"

#include <algorithm>
#include <cstdint>
#include <tuple>
#include <vector>

#include "zigzag_reduction.h"
#include "zigzag_runs.h"

std::vector<ZigzagInterval> compute_zigzag(const ZigzagMasks &masks,
                                           bool tconstruction,
                                           bool union_connect, int maxdim,
                                           bool exhaustive, uint32_t modulus,
                                           cubicalripser::Interrupt *interrupt,
                                           int num_threads) {
  const int top_dim = std::min<int>(maxdim, masks.spatial_dim - 1);
  if (top_dim < 0 || masks.frames == 0U)
    return {};

  // H_0 depends only on the 1-skeleton (0-cells and 1-cells) and is independent
  // of the coefficient field.
  const uint8_t max_cell_dim =
      (top_dim == 0) ? uint8_t{1} : masks.spatial_dim;

  std::vector<ZigzagInterval> intervals;
  {
    const ZigzagRunTable table = build_zigzag_runs(
        masks, tconstruction, union_connect, max_cell_dim, interrupt,
        num_threads);
    if (table.num_runs() == 0U)
      return {};
    reduce_coned_filtration(table, masks, tconstruction, top_dim, exhaustive,
                            top_dim == 0 ? 2U : modulus, interrupt, intervals);
  }

  std::sort(intervals.begin(), intervals.end(),
            [](const ZigzagInterval &a, const ZigzagInterval &b) {
              if (a.dim != b.dim)
                return a.dim < b.dim;
              if (a.birth != b.birth)
                return a.birth < b.birth;
              if (a.death != b.death)
                return a.death < b.death;
              for (int k = 0; k < 3; ++k) {
                if (a.birth_voxel[k] != b.birth_voxel[k])
                  return a.birth_voxel[k] < b.birth_voxel[k];
              }
              for (int k = 0; k < 3; ++k) {
                if (a.death_voxel[k] != b.death_voxel[k])
                  return a.death_voxel[k] < b.death_voxel[k];
              }
              return false;
            });
  return intervals;
}
