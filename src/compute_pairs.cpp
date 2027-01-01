// SPDX-License-Identifier: LGPL-3.0-or-later
/* compute_pairs.cpp

This file is part of CubicalRipser_3dim.
Copyright 2017-2018 Takeki Sudo and Kazushi Ahara.
Modified by Shizuo Kaji

This program is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE.  See the GNU Lesser General Public License for more details.
You should have received a copy of the GNU Lesser General Public License along
with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <iostream>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <time.h>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace std;

#include "coboundary_enumerator.h"
#include "compute_pairs.h"
#include "cube.h"
#include "dense_cubical_grids.h"
#include "radix_sort.h"
#include "reduce_columns.h"
#include "write_pairs.h"

void DensePivotTable::reset(DenseCubicalGrids *dcg, uint8_t target_dim) {
  clearing_bits.clear();
  ax = dcg->ax;
  ay = dcg->ay;
  az = dcg->az;
  cell_dim = target_dim;
  mask_count = dcg->cell_type_count(target_dim);
  if (mask_count == 0) {
    deactivate();
    return;
  }
  const size_t total_slots =
      static_cast<size_t>(ax) * static_cast<size_t>(ay) *
      static_cast<size_t>(az) * static_cast<size_t>(dcg->aw) *
      static_cast<size_t>(mask_count);
  slots.assign(total_slots, empty_value());
}

void DensePivotTable::compress_to_clearing_bits() {
  if (slots.empty()) {
    return;
  }
  const size_t total_slots = slots.size();
  clearing_bits.assign((total_slots + 63U) >> 6, 0ULL);
  for (size_t i = 0; i < total_slots; ++i) {
    if (slots[i] != empty_value()) {
      clearing_bits[i >> 6] |= 1ULL << (i & 63U);
    }
  }
  std::vector<uint32_t>().swap(slots);
}

ComputePairs::ComputePairs(DenseCubicalGrids *_dcg,
                           std::vector<WritePairs> &_wp)
    : dcg(_dcg), pivot_column_index(nullptr), dim(1), wp(&_wp),
      config(_dcg->config) { // dim starts at 1: union-find computes H_0
}

void ComputePairs::compute_pairs_main(vector<Cube> &ctr) {
  auto ctl_size = ctr.size();
  // Columns are numbered in 32 bits, with the top value marking an empty
  // pivot-table slot.
  if (ctl_size >= std::numeric_limits<uint32_t>::max()) {
    throw std::length_error("too many cells to reduce (at most 2^32 - 2 per dimension)");
  }
  if (config->verbose) {
    cout << "# columns to reduce: " << ctl_size << endl;
  }

  if (!pivot_column_index) {
    pivot_column_index = std::make_unique<DensePivotTable>();
  }
  pivot_column_index->reset(dcg, dim + 1);

  uint64_t num_apparent_pairs = 0;
  if (config->modulus != 2) {
    reduce_columns_modp(ctr, ctl_size, num_apparent_pairs);
  } else {
    reduce_columns<LazyColumn<F2>>(ctr, ctl_size, num_apparent_pairs);
  }

  if (config->verbose) {
    cout << "# apparent pairs: " << num_apparent_pairs << endl;
  }
}

// enumerate and sort columns for a new dimension
void ComputePairs::assemble_columns_to_reduce(vector<Cube> &ctr, uint8_t _dim) {
  dim = _dim;
  // The pivots of the previous dimension are needed only to skip their
  // cells (clearing) from now on, which a bitset records in less memory.
  if (pivot_column_index) {
    pivot_column_index->compress_to_clearing_bits();
  }
  ctr.clear();
  const uint8_t max_m = dcg->cell_type_count(dim);
  const size_t max_ctr_size =
      static_cast<size_t>(max_m) * static_cast<size_t>(dcg->ax) *
      static_cast<size_t>(dcg->ay) * static_cast<size_t>(dcg->az) *
      static_cast<size_t>(dcg->aw);
  // Cap reserve to avoid over-allocating when many cells are filtered by
  // threshold.
  const size_t reserve_target =
      std::min(max_ctr_size, static_cast<size_t>(8000000));
  ctr.reserve(reserve_target);
  const bool skip_paired_columns =
      pivot_column_index && pivot_column_index->active_for(dim);
  // Note: Stage 2 Morse PH filtering was explored and found unsound -- dropping
  // V-paired cells from ctr or from the working coboundary is NOT equivalent
  // to xor-ing with a trivial column {tau} when a lower-birth column naturally
  // picks tau up as its pivot.  A correct integration needs a rebuilt Morse
  // boundary operator over V-paths.
  for (uint8_t m = 0; m < max_m; ++m) {
    dcg->for_each_cell(dim, m, [&](double birth, uint32_t x, uint32_t y,
                                   uint32_t z, uint32_t w) {
      const uint64_t index = Cube::pack(x, y, z, w, m);
      if (!skip_paired_columns || !pivot_column_index->contains(index)) {
        ctr.emplace_back(birth, index);
      }
    });
  }
  clock_t start = clock();
  cubicalripser::sort_cubes_from_index_order(ctr);
  if (config->verbose) {
    clock_t end = clock();
    const double time =
        static_cast<double>(end - start) / CLOCKS_PER_SEC * 1000.0;
    cout << "Sorting took: " << time << endl;
  }
}
