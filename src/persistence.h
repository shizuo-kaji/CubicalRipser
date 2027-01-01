/* SPDX-License-Identifier: LGPL-3.0-or-later
 * This file is part of CubicalRipser.
 * See LICENSE and COPYING in the project root for full license terms.
 */
/* persistence.h

The persistent homology computation shared by the command-line programs and
the Python bindings.
*/

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "config.h"
#include "interrupt.h"
#include "write_pairs.h"

class DenseCubicalGrids;

// Converts grid voxels of a computed grid to input-array coordinates.
class InputCoordinates {
public:
  explicit InputCoordinates(const DenseCubicalGrids &dcg);

  // The input voxel at grid voxel (x, y, z, w), or -1 on every axis when it
  // lies outside the input: in the boundary padding, or NO_VOXEL.
  std::array<int64_t, 4> operator()(uint32_t x, uint32_t y, uint32_t z,
                                    uint32_t w) const {
    const uint32_t v[4] = {x, y, z, w};
    std::array<int64_t, 4> c{};
    for (int a = 0; a < 4; ++a) {
      const uint32_t u = v[a] - pad_[a]; // wraps below the input
      if (u >= size_[a])
        return {-1, -1, -1, -1};
      c[a] = u;
    }
    return c;
  }

private:
  uint32_t pad_[4];
  uint32_t size_[4];
};

// Persistence pairs, grouped by dimension, and the conversion of their voxels
// to input-array coordinates.
struct Persistence {
  std::vector<WritePairs> pairs;
  InputCoordinates input_voxel;
};

// Persistence of an input array of the shape dcg was constructed with;
// `values` has axis 0 varying fastest if fortran_order and the last axis
// otherwise.  config.method selects the ordinary computation (LINKFIND),
// which builds its grid in dcg, or the top dimension alone (ALEXANDER), which
// builds the grid of the dual construction instead.  A config.maxdim above
// dcg.max_homology_dim() is lowered to it; a negative one is rejected
// (std::invalid_argument).
// Input is double, float, uint8_t, int16_t, uint16_t or int32_t.  The grid and
// all computations stay in double.
template <typename Input>
Persistence compute_persistence(DenseCubicalGrids &dcg, const Input *values,
                                bool fortran_order, Config &config);

// Owning overload for callers (such as the CLI) whose input buffer is no
// longer needed once copied into the grid.
Persistence compute_persistence(DenseCubicalGrids &dcg,
                                std::vector<double> values,
                                bool fortran_order, Config &config);

// Writes `count` rows of `ph.pairs` starting at `first` into `dst` (with
// `columns` == 3, 9, or 11), converting deaths >= DBL_MAX / 2 to +inf when
// `inf_cutoff` is true.
void write_pair_rows(const Persistence &ph, size_t first, size_t count,
                     double *dst, size_t columns, bool inf_cutoff,
                     int num_threads,
                     cubicalripser::Interrupt *interrupt = nullptr);

// The threshold to compute with for a requested one, before the grid is
// constructed: NaN is rejected (std::invalid_argument), and a threshold above
// DBL_MAX (inf) means no threshold, as DBL_MAX does, since cells at the
// threshold never enter.
double checked_threshold(double threshold);

// The coefficient field F_p to compute over for a requested p: a prime below
// 2^31, otherwise std::invalid_argument.
uint32_t checked_modulus(int64_t p);
