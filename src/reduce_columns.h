// SPDX-License-Identifier: LGPL-3.0-or-later
/* reduce_columns.h

The cohomology column reduction of ComputePairs, with the heap working
column of lazy_column.h, written once for every coefficient field.
compute_pairs.cpp instantiates it over F_2 and compute_pairs_modp.cpp over
F_p, each in its own translation unit, so that the code compiled for F_2
stays as it is.  Include this file only from those two.

This file is part of CubicalRipser
Copyright 2017-2018 Takeki Sudo and Kazushi Ahara.
Modified by Shizuo Kaji

This program is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE.  See the GNU Lesser General Public License for more details.
You should have received a copy of the GNU Lesser General Public License along
with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <queue>
#include <unordered_map>
#include <utility>
#include <vector>

#include "coboundary_enumerator.h"
#include "compute_pairs.h"
#include "cube.h"
#include "dense_cubical_grids.h"
#include "interrupt.h"
#include "lazy_column.h"
#include "write_pairs.h"

// Not in the unnamed namespace: ComputePairs::reduce_columns, defined in both
// translation units, must name the same entities in each.
inline size_t suggested_cache_reserve(size_t column_count, uint32_t cache_size) {
  const size_t bounded_limit = std::min<size_t>(column_count, cache_size);
  const size_t expected_reduced = column_count / 8U + 1024U;
  return std::min(bounded_limit, expected_reduced) + 10U;
}

// Standard left-to-right cohomology column reduction, with the heap working
// column (LazyColumn).  It stays a template instantiated once per field:
// improvements to it were measured in that form, and its inlining is
// sensitive.
template <typename Column>
void ComputePairs::reduce_columns(vector<Cube> &ctr, size_t ctl_size,
                                  uint64_t &num_apparent_pairs) {
  // Pairs are appended to the output in place.
  std::vector<WritePairs> &pairs = *wp;

  CachedColumn batch_column;
  batch_column.reserve((dcg->dim == 4) ? 8u : 6u);
  CoboundaryEnumerator cofaces(dcg, dim);
  unordered_map<uint32_t, typename Column::Stored> recorded_wc;
  queue<uint32_t> cached_column_idx;
  recorded_wc.max_load_factor(0.7f);
  recorded_wc.reserve(suggested_cache_reserve(ctl_size, config->cache_size));
  const bool bounded_cache = static_cast<size_t>(config->cache_size) < ctl_size;
  Column working_coboundary;
  working_coboundary.reserve(64);
  working_coboundary.set_up(*dcg, dim, ctl_size);
  // Scratch for LazyColumn::reduced().  As members of LazyColumn, or of one
  // struct, these made 4D H1 4-8% slower than as separate variables (Apple
  // clang, arm64).
  typename Column::Stored runs, runs_tmp;
  vector<size_t> run_ends, run_ends_tmp;
  // Emergent columns are never cached.  Their pivot-table entries carry this
  // tag in the top bit, so adding one skips the cache lookup.  Column indices
  // need that bit from 2^31 - 1 columns on, and then there is no tag.
  const uint32_t emergent_tag = (ctl_size < 0x7fffffffU) ? 0x80000000U : 0U;

  for (uint32_t i = 0; i < ctl_size; ++i) {
    if (i % 256 == 0)
      cubicalripser::check_interrupt(config->interrupt);
    working_coboundary.clear();
    double birth = ctr[i].birth;
    auto j = i;
    bool j_emergent = false;
    Cube pivot;
    bool might_be_apparent_pair = true;
    bool found_apparent_pair = false;
    int num_recurse = 0;

    for (;;) { // until the column is cleared or gets a new pivot
      bool cache_hit = false;
      if (i != j && !j_emergent) {
        auto findWc = recorded_wc.find(j);
        if (findWc != recorded_wc.end()) {
          cache_hit = true;
          working_coboundary.add_cached(findWc->second);
        }
      }
      if (!cache_hit) {
        batch_column.clear();
        cofaces.setCoboundaryEnumerator(ctr[j]);
        const double column_birth = ctr[j].birth;
        while (cofaces.hasNextCoface()) {
          batch_column.push_back(cofaces.nextCoface);
          if (might_be_apparent_pair &&
              (column_birth == cofaces.nextCoface.birth)) {
            auto apparent = pivot_column_index->insert(
                cofaces.nextCoface.index, i | emergent_tag);
            if (apparent.second) { // inserted
              found_apparent_pair = true;
              ++num_apparent_pairs;
              working_coboundary.note_apparent_pivot(i, ctr[i],
                                                     cofaces.nextCoface);
              break;
            }
            might_be_apparent_pair = false;
          }
        }
        if (found_apparent_pair) {
          break;
        }
        // A freshly enumerated coboundary still has duplicates; the heap
        // absorbs them on pop.
        working_coboundary.add_fresh(ctr[j], batch_column);
      }
      pivot = working_coboundary.pop_pivot();
      if (pivot.index != NONE) {
        auto insert_result = pivot_column_index->insert(pivot.index, i);
        if (!insert_result.second) { // found existing entry
          j = insert_result.first & ~emergent_tag;
          j_emergent = (insert_result.first & emergent_tag) != 0U;
          working_coboundary.scale_to_cancel(j);
          num_recurse++;
          continue;
        }
        // new pivot inserted
        working_coboundary.note_pivot(i);
        if (num_recurse >= config->min_recursion_to_cache) {
          // The cached columns the working column reads stay in place:
          // unordered_map does not move its elements on rehash, and the
          // bounded cache erases one only after this.
          recorded_wc.emplace(i, working_coboundary.reduced(
                                     runs, runs_tmp, run_ends, run_ends_tmp));
          if (bounded_cache) {
            cached_column_idx.push(i);
            if (cached_column_idx.size() > config->cache_size) {
              recorded_wc.erase(cached_column_idx.front());
              cached_column_idx.pop();
            }
          }
        }
        double death = pivot.birth;
        if (birth != death) {
          const auto b = dcg->ParentVoxel(dim, ctr[i]);
          const auto d = dcg->ParentVoxel(dim + 1, pivot);
          pairs.emplace_back(dim, birth, death, b[0], b[1], b[2], b[3],
                             d[0], d[1], d[2], d[3]);
        }
        break;
      }

      if (birth != dcg->threshold) {
        const auto b = dcg->ParentVoxel(dim, ctr[i]);
        pairs.emplace_back(dim, birth, dcg->threshold, b[0], b[1], b[2], b[3],
                           NO_VOXEL, NO_VOXEL, NO_VOXEL, NO_VOXEL);
      }
      break;
    }
  }
}
