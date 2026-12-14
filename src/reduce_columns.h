/* reduce_columns.h

The cohomology column reduction of ComputePairs and its working column,
written once for every coefficient field.  A field is a class of
coefficients (F2 below; Fp in compute_pairs_modp.cpp) that LazyColumn
derives from:

  Entry, Heap, Span, Sum  a cell with its coefficient, a heap of entries,
                          a cached column added and its factor, and a sum of
                          coefficients
  cube(e)                 the cell of an entry
  term(cell, coface)      the entry of coface in the coboundary of cell,
                          times the factor of the column being added
  combine(e, f)           adds f to e, an entry of the same cell; false when
                          the sum is zero
  accumulate(s, e|span)   adds an entry, or the head of a cached column times
                          its factor, to a sum
  nonzero(s), entry(c, s) whether a sum is nonzero, and the entry it makes
  push_span, append       store a cached column added, and copy what is left
                          of it times its factor
  set_up, reset           before the reduction, and before each column
  note_apparent_pivot, scale_to_cancel, note_pivot
                          record the coefficient of each pivot, and from it
                          the factor of the next column added

Over F_2 all of these are the identity, a constant or nothing, so the code
compiled for F_2 is that of the reduction over F_2 alone.  compute_pairs.cpp
instantiates it over F_2 and compute_pairs_modp.cpp over F_p, each in its own
translation unit.  Include this file only from those two.  The fields and
LazyColumn are internal to each (unnamed namespace); ComputePairs::
reduce_columns, defined in both, names only what is common to both.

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
#include "write_pairs.h"

namespace {

// Coefficients in F_2.  An entry of a column is its cube, and a sum of
// columns keeps the cubes that occur in it an odd number of times.  Nothing
// is recorded: every pivot has coefficient 1, and so has every column added.
struct F2 {
  typedef Cube Entry;
  typedef CubeQue Heap;
  typedef std::pair<const Cube *, const Cube *> Span;
  typedef unsigned Sum; // the number of occurrences

  static const Cube &cube(const Cube &entry) { return entry; }
  void set_up(const DenseCubicalGrids &, uint8_t, size_t) {}
  void reset() {}
  const Cube &term(const Cube &, const Cube &coface) const { return coface; }
  bool combine(Cube &, const Cube &) const { return false; }
  Sum accumulate(Sum sum, const Cube &) const { return sum + 1; }
  Sum accumulate(Sum sum, const Span &) const { return sum + 1; }
  bool nonzero(Sum sum) const { return (sum & 1U) != 0U; }
  const Cube &entry(const Cube &cube, Sum) const { return cube; }
  void push_span(vector<Span> &spans, const Cube *begin,
                 const Cube *end) const {
    spans.emplace_back(begin, end);
  }
  void append(vector<Cube> &out, const Span &span) const {
    out.insert(out.end(), span.first, span.second);
  }
  void note_apparent_pivot(uint32_t, const Cube &, const Cube &) {}
  void scale_to_cancel(const Cube &, uint32_t) {}
  void note_pivot(const Cube &, uint32_t) {}
};

// The heap working column.  A cached column added to it is not copied into
// the heap: it stays in the cache, sorted pivot first, and is read through a
// cursor, with a second heap ordering the cursors by the cube they point at.
// Only freshly enumerated coboundaries go into the entry heap.  The pivot is
// held outside both heaps; the column added next has the same pivot, which
// cancels it.
template <typename Field>
class LazyColumn : private Field {
  typedef typename Field::Entry Entry;
  typedef typename Field::Span Span;
  struct Cursor {
    Cube head;
    uint32_t span;
  };
  struct CursorLess {
    bool operator()(const Cursor &a, const Cursor &b) const {
      return CubeComparator()(a.head, b.head);
    }
  };

public:
  // A column sorted pivot first, as the cache keeps it.
  typedef vector<Entry> Stored;

  using Field::note_apparent_pivot;
  using Field::set_up;

  void reserve(size_t n) { fresh.reserve(n); }

  void clear() {
    fresh.clear();
    spans.clear();
    heads.clear();
    held = Entry();
    Field::reset();
  }

  // Add a cached column whose pivot is the held one.  Its storage must stay
  // in place until the column is cleared.
  void add_cached(const Stored &column) {
    held = Entry(); // column.front() cancels it
    if (column.size() > 1) {
      this->push_span(spans, column.data() + 1, column.data() + column.size());
      heads.push_back({Field::cube(column[1]),
                       static_cast<uint32_t>(spans.size() - 1)});
      std::push_heap(heads.begin(), heads.end(), CursorLess());
    }
  }

  // Add the coboundary of cell, whose cofaces are cubes; they may repeat.
  void add_fresh(const Cube &cell, const CachedColumn &cubes) {
    bool holding = Field::cube(held).index != NONE;
    for (const auto &cube : cubes) {
      if (holding && cube.index == Field::cube(held).index) {
        holding = false;
        Entry sum = held; // over F_p the two need not cancel
        if (this->combine(sum, this->term(cell, cube))) {
          fresh.push(sum);
        }
      } else {
        fresh.push(this->term(cell, cube));
      }
    }
    if (holding) {
      fresh.push(held);
    }
    held = Entry();
  }

  // The largest cube with a nonzero coefficient (over F_2, present an odd
  // number of times), which is then held; Cube() for the zero column.
  Cube pop_pivot() {
    const CubeComparator less;
    const CursorLess cursor_less;
    while (!fresh.empty() || !heads.empty()) {
      const Cube top =
          (heads.empty() || (!fresh.empty() &&
                             !less(Field::cube(fresh.top()), heads.front().head)))
              ? Field::cube(fresh.top())
              : heads.front().head;
      typename Field::Sum sum = 0;
      while (!fresh.empty() && Field::cube(fresh.top()).index == top.index) {
        sum = this->accumulate(sum, fresh.top());
        fresh.pop();
      }
      while (!heads.empty() && heads.front().head.index == top.index) {
        const uint32_t s = heads.front().span;
        std::pop_heap(heads.begin(), heads.end(), cursor_less);
        heads.pop_back();
        auto &span = spans[s];
        sum = this->accumulate(sum, span);
        if (++span.first != span.second) {
          heads.push_back({Field::cube(*span.first), s});
          std::push_heap(heads.begin(), heads.end(), cursor_less);
        }
      }
      if (this->nonzero(sum)) {
        held = this->entry(top, sum);
        return Field::cube(held);
      }
    }
    held = Entry();
    return Field::cube(held);
  }

  // The held pivot is that of column j: the column added next is multiplied
  // so that it cancels it.
  void scale_to_cancel(uint32_t j) { Field::scale_to_cancel(held, j); }

  // The held pivot is new: it is that of column i.
  void note_pivot(uint32_t i) { Field::note_pivot(held, i); }

  // The column, sorted pivot first without repeats, as an exact-size vector.
  // The four arguments are scratch.
  Stored reduced(Stored &runs, Stored &runs_tmp, vector<size_t> &ends,
                 vector<size_t> &ends_tmp);

private:
  // Two columns sorted in CubeComparator-descending order, without repeats,
  // summed into out.
  void merge_descending(const Entry *a, const Entry *a_end, const Entry *b,
                        const Entry *b_end, Stored &out) const;

  typename Field::Heap fresh;
  // [cursor, end) of each added cached column, with its factor over F_p.
  vector<Span> spans;
  vector<Cursor> heads; // a heap under CursorLess
  Entry held;
};

template <typename Field>
void LazyColumn<Field>::merge_descending(const Entry *a, const Entry *a_end,
                                         const Entry *b, const Entry *b_end,
                                         Stored &out) const {
  const CubeComparator less;
  while (a != a_end && b != b_end) {
    if (Field::cube(*a).index == Field::cube(*b).index) {
      Entry sum = *a;
      if (this->combine(sum, *b)) {
        out.push_back(sum);
      }
      ++a;
      ++b;
    } else if (less(Field::cube(*b), Field::cube(*a))) {
      out.push_back(*a++);
    } else {
      out.push_back(*b++);
    }
  }
  out.insert(out.end(), a, a_end);
  out.insert(out.end(), b, b_end);
}

template <typename Field>
typename LazyColumn<Field>::Stored
LazyColumn<Field>::reduced(Stored &runs, Stored &runs_tmp,
                           vector<size_t> &ends, vector<size_t> &ends_tmp) {
  // The held pivot and the fresh entries left, sorted and with equal cells
  // summed, make the first run; what is left of each cached column is
  // another.  The runs are summed pairwise until one is left.
  vector<Entry> &items = fresh.container();
  const CubeComparator less;
  std::sort(items.begin(), items.end(), [&less](const Entry &a, const Entry &b) {
    return less(Field::cube(b), Field::cube(a));
  });
  runs.clear();
  ends.clear();
  if (Field::cube(held).index != NONE) {
    runs.push_back(held);
  }
  for (size_t k = 0; k < items.size();) {
    if (k + 1 < items.size() &&
        Field::cube(items[k]).index == Field::cube(items[k + 1]).index) {
      // A nonzero sum goes on to meet the next entry of the same cell.
      k += this->combine(items[k + 1], items[k]) ? 1U : 2U;
    } else {
      runs.push_back(items[k++]);
    }
  }
  items.clear();
  ends.push_back(runs.size());
  for (const auto &span : spans) {
    if (span.first != span.second) {
      this->append(runs, span);
      ends.push_back(runs.size());
    }
  }
  while (ends.size() > 1) {
    runs_tmp.clear();
    ends_tmp.clear();
    size_t start = 0;
    size_t r = 0;
    for (; r + 1 < ends.size(); r += 2) {
      merge_descending(runs.data() + start, runs.data() + ends[r],
                       runs.data() + ends[r], runs.data() + ends[r + 1],
                       runs_tmp);
      ends_tmp.push_back(runs_tmp.size());
      start = ends[r + 1];
    }
    if (r < ends.size()) {
      runs_tmp.insert(runs_tmp.end(), runs.begin() + start,
                      runs.begin() + ends[r]);
      ends_tmp.push_back(runs_tmp.size());
    }
    runs.swap(runs_tmp);
    ends.swap(ends_tmp);
  }
  Stored column(runs.begin(), runs.end());
  // Do not keep the scratch of an exceptionally long column.
  if (runs.capacity() > (1U << 16) || runs_tmp.capacity() > (1U << 16)) {
    Stored().swap(runs);
    Stored().swap(runs_tmp);
  }
  return column;
}

} // namespace

// Outside the unnamed namespace: ComputePairs::reduce_columns, defined in both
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
