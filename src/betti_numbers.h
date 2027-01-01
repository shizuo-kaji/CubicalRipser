// SPDX-License-Identifier: LGPL-3.0-or-later
/* betti_numbers.h

This file is part of CubicalRipser
Modified by Shizuo Kaji

Streaming connected-component and bitwise Euler-characteristic Betti-number
computation for binary masks with at most three non-singleton spatial axes.
*/

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "interrupt.h"

struct BinaryMaskBatch {
  const uint8_t *data = nullptr;
  uint8_t leading_dim = 0;
  size_t leading_shape[2] = {1, 1};
  int64_t leading_stride[2] = {0, 0};
  uint8_t spatial_dim = 0;
  size_t shape[4] = {1, 1, 1, 1};
  int64_t stride[4] = {0, 0, 0, 0};
  bool tconstruction = true;
  int maxdim = 2;
  int num_threads = 0;
  cubicalripser::Interrupt *interrupt = nullptr;
};

// Number of Betti degrees to output in `[1, spatial_dims]`, avoiding signed
// overflow when `maxdim` is `INT_MAX`.
inline int betti_degree_count(int spatial_dims, int maxdim) noexcept {
  return 1 + std::min<int>(spatial_dims - 1, std::max<int>(0, maxdim));
}

// Returns true if the spatial shape has 1 to 4 non-empty axes and at most 3
// axes of length > 1.  Genuine 4D masks with 4 axes > 1 use compute_ph instead.
bool supports_fast_betti(const size_t *shape, uint8_t spatial_dim) noexcept;

// Writes `betti_degree_count(spatial_dim, maxdim)` Betti numbers per mask into
// `out` (total `batch_count * degrees` entries).
void compute_betti_numbers(const BinaryMaskBatch &batch, int64_t *out);
