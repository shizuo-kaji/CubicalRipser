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

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "config.h"
#include "write_pairs.h"

class DenseCubicalGrids;

// Compact representative cycles matched 1-to-1 to the rows of `pairs`.
// - When `want_int32_table` is true (`representatives="array"`), `cells` holds
//   one contiguous `(total_cells, cols)` `int32_t` table (`[x, y, z, type]` or
//   `[x, y, z, w, type]`).
// - When `want_int32_table` is false (`representatives=True`), `packed_pages`
//   holds 4-MiB pages of packed 64-bit `Cube::index` words so each page can be
//   freed back to the OS as Python list construction consumes it.
struct PackedRepresentativeCycles {
  static constexpr size_t kPageShift = 19; // 524,288 cells = 4 MiB per page
  static constexpr size_t kPageSize = size_t{1} << kPageShift;
  static constexpr size_t kPageMask = kPageSize - 1u;

  size_t cols = 4;
  std::vector<size_t> offsets;
  std::unique_ptr<int32_t[]> cells;
  std::vector<std::unique_ptr<uint64_t[]>> packed_pages;
};

PackedRepresentativeCycles
compute_packed_representatives(DenseCubicalGrids *dcg, const Config &config,
                               const std::vector<WritePairs> &pairs,
                               bool want_int32_table = true);
