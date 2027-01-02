/* SPDX-License-Identifier: LGPL-3.0-or-later
 * This file is part of CubicalRipser.
 * See LICENSE and COPYING in the project root for full license terms.
 */
/* critical_pairs.cpp

Persistence of a 3D or 4D grid from the cells that apparent pairs leave
unpaired.

The cells of one dimension are ordered by birth and, at equal births, by
decreasing packed index: this is the order of the cohomology reduction in
compute_pairs.cpp, whose columns run from the youngest cell to the oldest.
A k-cell s and a (k+1)-cell t form an apparent pair when t is the oldest
cofacet of s and s is the youngest facet of t.  An apparent pair is a
persistence pair of that order, and in both constructions its two cells have
the same birth, so it contributes nothing to the output.  Whether a cell is
in an apparent pair is decided by the values around it alone, so such cells
are never listed.  The output is that of joint_pairs.cpp and
compute_pairs.cpp: the same pairs, with the same cells, in the same order.

- One scan of the grid, in storage order and on config.num_threads threads,
  marks the cells in apparent pairs and lists the others (the critical
  cells), which are then sorted into the order of the reduction's columns.

- H_0 is the union-find of joint_pairs.cpp over the critical edges, in which
  a vertex in an apparent pair starts joined to the other end of its edge.
  When joint_pairs.cpp reaches that edge, the vertex is still alone and is
  the end that dies, so no root changes there: the roots are those of the
  critical edges alone, and all of them are critical vertices.  The critical
  vertices the two ends of each edge hang from are found on all threads; the
  union-find itself, over the critical vertices only, runs on one.

- The top dimension d - 1 is a union-find too: a (d-1)-cell has at most two
  cofacets, so its reduced column is the pair of the roots of their
  components (the cells outside the complex are one more component, which
  never dies), and its pivot is the root that comes first.  A d-cell in an
  apparent pair starts joined to the other cofacet of its facet.

- H_k in between is the reduction of compute_pairs.cpp over the critical
  k-cells, with the rows changed in two ways that keep every pivot:
  * A (k+1)-cell whose own column is not zero, as one in an apparent pair
    with a cofacet or one that merges two components of the top dimension,
    is never the pivot of a k-column (the coboundary of a column is zero),
    so such rows are dropped.
  * A (k+1)-cell in an apparent pair with a facet is the pivot of that
    facet's column, the first column that contains it.  Adding that column
    wherever the cell appears, not only where it is the pivot, is an addition
    of an earlier column; done on all threads before the reduction, it
    leaves short columns over the critical rows alone.
  What is left is a small matrix, which all threads reduce together (see
  CriticalPairs::Impl::reduce).  The pivots of a matrix do not depend on the
  order of the additions as long as each is of an earlier column, so the
  pairs are those of compute_pairs.cpp; they are appended in the order of
  the columns once the reduction is over.  The cache settings of
  compute_pairs.cpp (min_recursion_to_cache, cache_size) are not used: every
  reduced column is kept, as 4 bytes a row (over F_p 5, 6 or 8, with its
  coefficient in as few bytes as p needs).

- That reduction is over F_2 or F_p (Config::modulus), with the fields and
  the working column of lazy_column.h.  Everything else is the same over
  every field.  A cell has coefficient +-1 in the boundary of each cofacet,
  so an apparent pair is a pair over every field.  The top dimension's
  union-find reduces the incidence matrix of a graph, whose minors are 0 or
  +-1: the ranks of its submatrices, and so its pivots and the rows it drops
  from the dimension below, are those of every field.

- Periodic axes change only the neighbors of the cells at their two ends
  (CellTables) and, with every axis periodic, add the class of the torus in
  dimension d.

- For representatives.cpp, the same computation runs with equal births
  ordered by increasing packed index, by complementing every index
  (kReversed).

This file is part of CubicalRipser
Modified by Shizuo Kaji

This program is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE.  See the GNU Lesser General Public License for more details.
You should have received a copy of the GNU Lesser General Public License along
with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

#include "critical_pairs.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <utility>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

#include "compute_pairs.h"
#include "cube.h"
#include "cubical_cells.h"
#include "dense_cubical_grids.h"
#include "interrupt.h"
#include "lazy_column.h"
#include "parallel.h"
#include "radix_sort.h"
#include "union_find.h"
#include "write_pairs.h"

namespace {

constexpr int kMaxNeighbors = 8;
// Cells are numbered by the position of their anchor value in the padded
// array.  Position 0 holds padding and stands for the cells outside the
// complex.
constexpr uint32_t kOutside = 0;
constexpr uint32_t kNoCell = std::numeric_limits<uint32_t>::max();

// A cofacet or facet of a cell.
struct Neighbor {
  int64_t delta; // step in the padded array from the cell's anchor value
  uint8_t type;
  // For cofacets: whether the anchor is at another x, and the axes on which
  // it is at the last coordinate, (last & keep) | wrapped when the cell is on
  // those in `last`.
  bool across_x;
  uint8_t keep, wrapped;
};

// The bits XORed into the packed index of every cell for the reversed order.
// The top bit stays 0, so no index becomes NONE.
constexpr uint64_t kReversed = 0x7fffffffffffffffULL;

// The cofacets of every cell type in the order the reduction enumerates them
// (decreasing index), and the facets by increasing index, except that the
// facets of an edge start with its anchor, the end that joint_pairs.cpp lets
// die at a tie (in the reversed order, they are by increasing index too).
//
// On a periodic axis, the neighbor one step past the end is at the other end.
// `ends` holds the periodic axes on which the cell is at the end where this
// happens: the first coordinate for the cofacets, the last for the facets.
struct CellTables {
  uint8_t types[5] = {0, 0, 0, 0, 0};
  uint8_t coface_count[5][cubical_cells::kMaxTypes] = {};
  Neighbor coface[5][cubical_cells::kMaxTypes][kMaxNeighbors] = {};
  uint8_t facet_count[5][cubical_cells::kMaxTypes] = {};
  Neighbor facet[5][cubical_cells::kMaxTypes][kMaxNeighbors] = {};
  // The same steps in Cube::index, with the changes of type.
  uint64_t coface_step[5][cubical_cells::kMaxTypes][kMaxNeighbors] = {};
  uint64_t facet_step[5][cubical_cells::kMaxTypes][kMaxNeighbors] = {};

  CellTables(const DenseCubicalGrids &g, uint8_t ends, bool reversed) {
    const bool four_d = g.dim == 4;
    const uint8_t top = g.dim;
    const uint32_t length[4] = {g.ax, g.ay, g.az, g.aw};
    for (uint8_t k = 0; k <= top; ++k)
      types[k] = cubical_cells::type_count(four_d, k);
    struct Entry {
      Neighbor neighbor;
      uint64_t step;
    };
    std::vector<Entry> row;
    // The neighbor `shift` steps along axis a, of another type.
    auto neighbor = [&](int a, int shift, uint8_t from, uint8_t to) {
      const bool around = shift != 0 && ((ends >> a) & 1) != 0;
      const int64_t steps = around ? shift - shift * static_cast<int64_t>(length[a]) : shift;
      Neighbor n{};
      n.delta = steps * g.stride(a);
      uint64_t step = (static_cast<uint64_t>(steps) << (15 * a)) +
                      ((static_cast<uint64_t>(to) - from) << 60);
      if (reversed)
        step = ~step + 1;
      n.type = to;
      n.across_x = a == 0 && shift != 0;
      n.keep = static_cast<uint8_t>(shift != 0 ? ~(1u << a) : ~0u);
      n.wrapped = static_cast<uint8_t>(around ? 1u << a : 0u);
      row.push_back({n, step});
    };
    auto by_index = [](const Entry &a, const Entry &b) {
      return static_cast<int64_t>(a.step - b.step) < 0;
    };
    for (uint8_t k = 0; k < top; ++k) {
      for (uint8_t m = 0; m < types[k]; ++m) {
        const uint8_t axes = cubical_cells::axes_of(four_d, k, m);
        row.clear();
        for (int a = 0; a < top; ++a) {
          if (((axes >> a) & 1) != 0)
            continue;
          const uint8_t type = cubical_cells::type_of(
              four_d, static_cast<uint8_t>(k + 1), static_cast<uint8_t>(axes | (1u << a)));
          for (int shift = -1; shift < 1; ++shift)
            neighbor(a, shift, m, type);
        }
        std::sort(row.rbegin(), row.rend(), by_index);
        coface_count[k][m] = static_cast<uint8_t>(row.size());
        for (size_t i = 0; i < row.size(); ++i) {
          coface[k][m][i] = row[i].neighbor;
          coface_step[k][m][i] = row[i].step;
        }
      }
    }
    for (uint8_t k = 1; k <= top; ++k) {
      for (uint8_t m = 0; m < types[k]; ++m) {
        const uint8_t axes = cubical_cells::axes_of(four_d, k, m);
        row.clear();
        for (int a = 0; a < top; ++a) {
          if (((axes >> a) & 1) == 0)
            continue;
          const uint8_t type = cubical_cells::type_of(
              four_d, static_cast<uint8_t>(k - 1),
              static_cast<uint8_t>(axes & ~(1u << a)));
          for (int shift = 0; shift < 2; ++shift)
            neighbor(a, shift, m, type);
        }
        if (k > 1 || reversed)
          std::sort(row.begin(), row.end(), by_index);
        facet_count[k][m] = static_cast<uint8_t>(row.size());
        for (size_t i = 0; i < row.size(); ++i) {
          facet[k][m][i] = row[i].neighbor;
          facet_step[k][m][i] = row[i].step;
        }
      }
    }
  }
};

// Births and apparent pairs, read from the padded array.  A cell is given by
// the pointer p to its anchor value, its dimension k and its type m.  `tables`
// is indexed by CellTables' `ends`: `first` and `last` are the periodic axes
// on which the cell is at the first or the last coordinate.  Without Periodic
// they are taken to be 0.
template <bool T, bool Periodic = true> class Cells {
public:
  Cells(const DenseCubicalGrids &grid, const CellTables *tables)
      : g(grid), tables(tables) {}

  double birth(const double *p, uint8_t k, uint8_t m) const {
    return DenseCubicalGrids::fold_stencil<T>(p, g.stencil(k, m));
  }

  template <int Top, int K>
  double birth_fixed(const double *p, uint8_t m) const {
    constexpr int N = T ? (1 << (Top - K)) : (1 << K);
    return DenseCubicalGrids::fold<N, T>(p, g.stencil(K, m).offset);
  }

  template <int Top, int K>
  int oldest_coface_at_fixed(const double *p, uint8_t m, uint8_t first, double b) const {
    const Neighbor *c = at(first).coface[K][m];
    const int count = tables->coface_count[K][m];
    for (int i = 0; i < count; ++i) {
      if (birth_fixed<Top, K + 1>(p + c[i].delta, c[i].type) == b)
        return i;
    }
    return -1;
  }

  template <int Top, int K>
  int oldest_coface_fixed(const double *p, uint8_t m, uint8_t first, double limit,
                          double &b) const {
    const Neighbor *c = at(first).coface[K][m];
    const int count = tables->coface_count[K][m];
    int best = -1;
    b = limit;
    for (int i = 0; i < count; ++i) {
      const double cb = birth_fixed<Top, K + 1>(p + c[i].delta, c[i].type);
      if (cb < b) {
        b = cb;
        best = i;
      }
    }
    return best;
  }

  template <int Top, int K>
  int youngest_facet_fixed(const double *p, uint8_t m, uint8_t last, double &b) const {
    const Neighbor *f = at(last).facet[K][m];
    const int count = tables->facet_count[K][m];
    int best = 0;
    b = birth_fixed<Top, K - 1>(p + f[0].delta, f[0].type);
    for (int i = 1; i < count; ++i) {
      const double c = birth_fixed<Top, K - 1>(p + f[i].delta, f[i].type);
      if (c > b) {
        b = c;
        best = i;
      }
    }
    return best;
  }

  // In any filtration birth(facet) <= birth(cf) == b, and youngest_facet picks
  // the first maximum (strict >).  So (p, K, m) wins iff no earlier facet in
  // at(ends).facet[K + 1][cf.type] has birth == b.
  template <int Top, int K>
  int up_partner_fixed(const double *p, uint8_t m, uint8_t first, uint8_t last,
                       double b) const {
    const int c = oldest_coface_at_fixed<Top, K>(p, m, first, b);
    if (c < 0)
      return -1;
    const Neighbor &cf = at(first).coface[K][m][c];
    const double *q = p + cf.delta;
    const uint8_t ends = last_of(cf, last);
    const Neighbor *f = at(ends).facet[K + 1][cf.type];
    const int count = tables->facet_count[K + 1][cf.type];
    for (int i = 0; i < count; ++i) {
      if (f[i].type == m && q + f[i].delta == p)
        return c;
      if (birth_fixed<Top, K>(q + f[i].delta, f[i].type) == b)
        return -1;
    }
    return -1;
  }

  // `last` for a cofacet of a cell; nothing is wrapped unless Periodic.
  static uint8_t last_of(const Neighbor &coface, uint8_t last) {
    return Periodic ? static_cast<uint8_t>((last & coface.keep) | coface.wrapped) : uint8_t{0};
  }

private:
  const DenseCubicalGrids &g;
  const CellTables *const tables;

  const CellTables &at(uint8_t ends) const { return tables[Periodic ? ends : 0]; }
};

// One byte per position of the padded array.
class Mask {
public:
  // Allocates the bytes without initializing them.
  void allocate(size_t size) { bytes.reset(new uint8_t[size]); }
  void release() { bytes.reset(); }
  uint8_t *data() { return bytes.get(); }
  const uint8_t *data() const { return bytes.get(); }

private:
  std::unique_ptr<uint8_t[]> bytes;
};

// The position of the highest bit of x, which is not zero.
inline unsigned highest_bit(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
  return 63u - static_cast<unsigned>(__builtin_clzll(x));
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_ARM64))
  unsigned long at;
  _BitScanReverse64(&at, x);
  return static_cast<unsigned>(at);
#else
  unsigned at = 0;
  while (x >>= 1)
    ++at;
  return at;
#endif
}

// The position of the lowest bit of x, which is not zero.
inline unsigned lowest_bit(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
  return static_cast<unsigned>(__builtin_ctzll(x));
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_ARM64))
  unsigned long at;
  _BitScanForward64(&at, x);
  return static_cast<unsigned>(at);
#else
  unsigned at = 0;
  while ((x & 1u) == 0u) {
    x >>= 1;
    ++at;
  }
  return at;
#endif
}

// Asks for the memory at p ahead of its use.
inline void prefetch(const void *p) {
#if defined(__GNUC__) || defined(__clang__)
  __builtin_prefetch(p);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
  _mm_prefetch(static_cast<const char *>(p), _MM_HINT_T0);
#else
  (void)p;
#endif
}

// The place of a cell in the list of its dimension, by its packed index.
class RankMap {
public:
  // Over the cells of the list for which keep(cell) holds.
  template <typename Keep>
  RankMap(const std::vector<Cube> &list, unsigned workers, Keep keep)
      : cells(list.data()) {
    size_t capacity = 16;
    unsigned bits = 4;
    while (capacity < 2 * list.size() + 2) {
      capacity <<= 1;
      ++bits;
    }
    mask = capacity - 1;
    shift = 64 - bits;
    slots.reset(new std::atomic<uint32_t>[capacity]);
    std::atomic<uint32_t> *const s = slots.get();
    cubicalripser::parallel_blocks(capacity, workers,
                                   [s](unsigned, size_t begin, size_t end) {
                                     for (size_t i = begin; i < end; ++i)
                                       s[i].store(kNoCell, std::memory_order_relaxed);
                                   });
    // The keys differ, so each cell takes the first free slot from its home.
    cubicalripser::parallel_blocks(
        list.size(), workers, [this, s, &keep](unsigned, size_t begin, size_t end) {
          for (size_t r = begin; r < end; ++r) {
            if (!keep(cells[r]))
              continue;
            for (size_t i = home(cells[r].index);; i = (i + 1) & mask) {
              uint32_t free = kNoCell;
              if (s[i].compare_exchange_strong(free, static_cast<uint32_t>(r)))
                break;
            }
          }
        });
  }

  uint32_t find(uint64_t key) const {
    for (size_t i = home(key);; i = (i + 1) & mask) {
      const uint32_t r = slots[i].load(std::memory_order_relaxed);
      if (r == kNoCell || cells[r].index == key)
        return r;
    }
  }

  void prefetch_slot(uint64_t key) const { prefetch(&slots[home(key)]); }
  // After prefetch_slot.
  void prefetch_cell(uint64_t key) const {
    const uint32_t r = slots[home(key)].load(std::memory_order_relaxed);
    if (r != kNoCell)
      prefetch(&cells[r]);
  }
  void release() { slots.reset(); }

private:
  size_t home(uint64_t key) const {
    return static_cast<size_t>((key * 0x9E3779B97F4A7C15ULL) >> shift);
  }

  const Cube *cells;
  std::unique_ptr<std::atomic<uint32_t>[]> slots;
  size_t mask = 0;
  unsigned shift = 60;
};

// A set of row numbers that gives its largest member: one bit per row, and
// above each level one bit per word of it that is not zero.
class BitTree {
public:
  void resize(size_t rows) {
    depth = 0;
    size_t words = std::max<size_t>(1, (rows + 63) / 64);
    for (;;) {
      level[depth++].assign(words, 0);
      if (words == 1)
        break;
      words = (words + 63) / 64;
    }
  }

  void toggle(uint32_t row) {
    size_t at = row;
    for (int k = 0;; ++k) {
      uint64_t &word = level[k][at >> 6];
      const uint64_t before = word;
      word = before ^ (uint64_t{1} << (at & 63));
      // The bit above changes when the word becomes zero or stops being so.
      if (k + 1 == depth || (before != 0 && word != 0))
        return;
      at >>= 6;
    }
  }

  // The largest member, or kNoCell.
  uint32_t max() const {
    if (level[depth - 1][0] == 0)
      return kNoCell;
    size_t at = 0;
    for (int k = depth - 1; k >= 0; --k)
      at = (at << 6) | highest_bit(level[k][at]);
    return static_cast<uint32_t>(at);
  }

  // Emits all members in descending order and clears the tree in one pass.
  template <typename Emit> void drain_descending(Emit &&emit) {
    uint64_t top_word = level[depth - 1][0];
    if (top_word == 0)
      return;
    level[depth - 1][0] = 0;
    if (depth == 1) {
      do {
        const unsigned b = highest_bit(top_word);
        top_word ^= uint64_t{1} << b;
        emit(static_cast<uint32_t>(b));
      } while (top_word != 0);
      return;
    }
    uint64_t words[6];
    size_t indices[6];
    int k = depth - 1;
    words[k] = top_word;
    indices[k] = 0;
    for (;;) {
      if (k == 1) {
        uint64_t w1 = words[1];
        const size_t base1 = indices[1] << 6;
        do {
          const unsigned b1 = highest_bit(w1);
          w1 ^= uint64_t{1} << b1;
          const size_t idx0 = base1 | b1;
          uint64_t w0 = level[0][idx0];
          level[0][idx0] = 0;
          const uint32_t base0 = static_cast<uint32_t>(idx0 << 6);
          do {
            const unsigned b0 = highest_bit(w0);
            w0 ^= uint64_t{1} << b0;
            emit(base0 | b0);
          } while (w0 != 0);
        } while (w1 != 0);
        k = 2;
        while (k < depth && words[k] == 0)
          ++k;
        if (k >= depth)
          break;
      } else {
        const unsigned bk = highest_bit(words[k]);
        words[k] ^= uint64_t{1} << bk;
        const size_t child = (indices[k] << 6) | bk;
        --k;
        words[k] = level[k][child];
        level[k][child] = 0;
        indices[k] = child;
      }
    }
  }

private:
  std::vector<uint64_t> level[6]; // 64^6 > 2^32 rows
  int depth = 0;
};

// Words that keep their address until the arena is destroyed.
class WordArena {
public:
  uint32_t *allocate(size_t words) {
    if (words > left) {
      const size_t size = std::max(words, kChunkWords);
      std::unique_ptr<uint32_t[]> chunk(new uint32_t[size]);
      chunks.push_back(std::move(chunk));
      cursor = chunks.back().get();
      left = size;
    }
    uint32_t *const at = cursor;
    cursor += words;
    left -= words;
    return at;
  }

private:
  static constexpr size_t kChunkWords = size_t{1} << 18;
  std::vector<std::unique_ptr<uint32_t[]>> chunks;
  uint32_t *cursor = nullptr;
  size_t left = 0;
};

// A stored column (see CriticalPairs::Impl::reduce).
constexpr uint32_t kTailFlag = 0x80000000u;
constexpr uint32_t kTailWords = (sizeof(void *) + sizeof(uint32_t) - 1) / sizeof(uint32_t);

inline uint32_t block_size(const uint32_t *block) { return block[0] & ~kTailFlag; }

// Over F_p the coefficients of the n rows of a stored column follow the
// numbers of all its rows, as Coef: uint8_t for p < 2^8, uint16_t for
// p < 2^16, else uint32_t.  The words they take.
template <typename Field, typename Coef> inline uint32_t coef_words(uint32_t n) {
  if constexpr (Field::has_coefficients)
    return static_cast<uint32_t>((uint64_t{n} * sizeof(Coef) + sizeof(uint32_t) - 1) /
                                 sizeof(uint32_t));
  else
    return 0u;
}

// The k-th of the coefficients that start at `at`.
template <typename Coef> inline uint32_t load_coef(const uint32_t *at, uint32_t k) {
  Coef c;
  std::memcpy(&c, reinterpret_cast<const unsigned char *>(at) + sizeof(Coef) * k, sizeof(Coef));
  return c;
}

template <typename Coef>
inline void store_coefs(uint32_t *at, const std::vector<uint32_t> &coefs, size_t begin,
                        size_t end) {
  unsigned char *to = reinterpret_cast<unsigned char *>(at);
  for (size_t k = begin; k < end; ++k, to += sizeof(Coef)) {
    const Coef c = static_cast<Coef>(coefs[k]);
    std::memcpy(to, &c, sizeof(Coef));
  }
}

template <typename Coef>
inline void store_coef_at(uint32_t *at, uint32_t k, uint32_t val) {
  const Coef c = static_cast<Coef>(val);
  std::memcpy(reinterpret_cast<unsigned char *>(at) + sizeof(Coef) * k, &c, sizeof(Coef));
}

template <typename Field, typename Coef>
inline const typename LazyColumn<Field>::Stored *block_tail(const uint32_t *block) {
  if ((block[0] & kTailFlag) == 0u)
    return nullptr;
  const uint32_t count = block_size(block);
  const typename LazyColumn<Field>::Stored *tail;
  std::memcpy(&tail, block + 1 + count + coef_words<Field, Coef>(count), sizeof(tail));
  return tail;
}

// The coefficient of the pivot of a stored column that is not zero.
template <typename Field, typename Coef> inline uint32_t pivot_coef(const uint32_t *block) {
  if constexpr (Field::has_coefficients)
    return load_coef<Coef>(block + 1 + block_size(block), 0);
  else
    return 1u;
}

// The coefficients of the rows of the column at work, by row number: pages
// of kPage rows, each taken from a pool when a row of its own is first added
// to and given back, zeroed, once the column is emptied.  The pool keeps as
// many pages as one column of its thread touched at most, which for most
// input is a small part of the rows; finding a coefficient takes two loads.
template <typename Coef> class PagedCoefs {
public:
  void set_up(size_t rows) { pages.assign((rows >> kShift) + 1, kNoCell); }

  // The coefficient of row, 0 until one is set.
  Coef &at(uint32_t row) {
    uint32_t &page = pages[row >> kShift];
    if (page == kNoCell)
      page = take(row >> kShift);
    return pool[(static_cast<size_t>(page) << kShift) | (row & kMask)];
  }

  uint32_t get(uint32_t row) const {
    const uint32_t page = pages[row >> kShift];
    return page == kNoCell ? 0u : pool[(static_cast<size_t>(page) << kShift) | (row & kMask)];
  }

  // Reads and zeroes a live row's coefficient during drain.
  uint32_t take_and_zero(uint32_t row) {
    const uint32_t page = pages[row >> kShift];
    Coef &slot = pool[(static_cast<size_t>(page) << kShift) | (row & kMask)];
    const uint32_t c = slot;
    slot = Coef{0};
    return c;
  }

  // Recycles pages when every coefficient in them is already 0.
  void release_zeroed_pages() {
    for (const uint32_t at : taken) {
      spare.push_back(pages[at]);
      pages[at] = kNoCell;
    }
    taken.clear();
  }

private:
  static constexpr unsigned kShift = 8;
  static constexpr uint32_t kPage = 1u << kShift, kMask = kPage - 1;

  uint32_t take(uint32_t at) {
    taken.push_back(at);
    if (!spare.empty()) {
      const uint32_t page = spare.back();
      spare.pop_back();
      return page;
    }
    const uint32_t page = static_cast<uint32_t>(pool.size() >> kShift);
    pool.resize(pool.size() + kPage, Coef{0});
    return page;
  }

  std::vector<uint32_t> pages; // the page of the pool for each kPage rows
  std::vector<uint32_t> taken; // the pages of the rows in use
  std::vector<uint32_t> spare; // the pages of the pool not in use
  std::vector<Coef> pool;
};

// The rows of the column at work over the critical cells (see
// CriticalPairs::Impl::reduce).  Over F_2 the set of them, which gives the
// largest, with toggle and max of BitTree called as they are.
template <typename Field, typename Coef> class WorkRows : public BitTree {
public:
  void set_up(size_t rows, const Field &) { resize(rows); }
  // The factor by which a column whose pivot, row, has coefficient c cancels
  // row here.
  uint32_t cancel_factor(uint32_t, uint32_t) const { return 1u; }
  void drain(std::vector<uint32_t> &ranks, std::vector<uint32_t> &) {
    drain_descending([&ranks](uint32_t r) { ranks.push_back(r); });
  }
  // After the column is emptied.
  void forget() {}
};

// Over F_p the set of the rows with a nonzero coefficient, and those
// coefficients, as Coef.
template <typename Coef> class WorkRows<Fp, Coef> {
public:
  void set_up(size_t rows, const Fp &field) {
    tree.resize(rows);
    coefs.set_up(rows);
    f = field.arithmetic();
  }
  // Adds c times the row.
  void add(uint32_t row, uint32_t c) {
    Coef &x = coefs.at(row);
    const bool was = x != 0;
    x = static_cast<Coef>(f.add(x, c));
    if (was != (x != 0))
      tree.toggle(row);
  }
  uint32_t max() const { return tree.max(); }
  uint32_t coef(uint32_t row) const { return coefs.get(row); }
  uint32_t cancel_factor(uint32_t row, uint32_t c) const {
    return f.mul(f.neg(coef(row)), f.inv(c));
  }
  void drain(std::vector<uint32_t> &ranks, std::vector<uint32_t> &out_coefs) {
    tree.drain_descending([this, &ranks, &out_coefs](uint32_t r) {
      ranks.push_back(r);
      out_coefs.push_back(coefs.take_and_zero(r));
    });
    coefs.release_zeroed_pages();
  }
  void forget() { coefs.release_zeroed_pages(); }

private:
  BitTree tree;
  PagedCoefs<Coef> coefs;
  PrimeField f;
};

// Stable LSD radix sort by key(cube), skipping the digits all cubes share.
template <typename Key>
void radix_sort(std::vector<Cube> &cubes, std::vector<Cube> &buffer, Key key) {
  constexpr unsigned kBits = 11;
  constexpr size_t kBuckets = size_t{1} << kBits;
  const size_t n = cubes.size();
  if (n < 2)
    return;
  buffer.resize(n);
  std::array<size_t, kBuckets> histogram;
  std::vector<Cube> *src = &cubes;
  std::vector<Cube> *dst = &buffer;
  for (unsigned shift = 0; shift < 64; shift += kBits) {
    histogram.fill(0);
    for (const Cube &cube : *src)
      ++histogram[(key(cube) >> shift) & (kBuckets - 1)];
    if (histogram[(key((*src)[0]) >> shift) & (kBuckets - 1)] == n)
      continue; // one digit: nothing to move
    size_t offset = 0;
    for (size_t &h : histogram) {
      const size_t count = h;
      h = offset;
      offset += count;
    }
    for (const Cube &cube : *src)
      (*dst)[histogram[(key(cube) >> shift) & (kBuckets - 1)]++] = cube;
    std::swap(src, dst);
  }
  if (src != &cubes)
    cubes.swap(buffer);
}

// Into the order of the reduction's columns: by decreasing birth and, at
// equal births, by increasing packed index.
void sort_columns(std::vector<Cube> &cubes) {
  if (cubes.size() < 4096) {
    std::sort(cubes.begin(), cubes.end(), CubeComparator());
    return;
  }
  std::vector<Cube> buffer;
  radix_sort(cubes, buffer, [](const Cube &c) { return c.index; });
  radix_sort(cubes, buffer, [](const Cube &c) {
    return ~cubicalripser::double_to_monotone_uint(c.birth);
  });
}

// The cells of all parts in that order, on several threads: the cells are
// split at cells drawn from them into groups that follow one another, and
// each group is sorted.  The parts are emptied.
void sort_columns(const std::vector<std::vector<Cube> *> &parts, unsigned workers,
                  std::vector<Cube> &out) {
  constexpr size_t kGroups = 256, kDrawn = 16;
  std::vector<size_t> start(parts.size() + 1, 0);
  size_t n = 0;
  for (size_t t = 0; t < parts.size(); ++t) {
    start[t] = n;
    n += parts[t]->size();
  }
  start[parts.size()] = n;
  out.clear();
  if (workers <= 1 || n < (size_t{1} << 16)) {
    out.reserve(n);
    for (std::vector<Cube> *part : parts) {
      out.insert(out.end(), part->begin(), part->end());
      std::vector<Cube>().swap(*part);
    }
    sort_columns(out);
    return;
  }
  const CubeComparator before;
  std::vector<Cube> drawn;
  drawn.reserve(kGroups * kDrawn);
  for (size_t k = 0; k < kGroups * kDrawn; ++k) {
    const size_t at = static_cast<size_t>(
        ((static_cast<uint64_t>(k) * 0x9E3779B97F4A7C15ULL) >> 11) % n);
    const size_t t = static_cast<size_t>(
        std::upper_bound(start.begin(), start.end(), at) - start.begin() - 1);
    drawn.push_back((*parts[t])[at - start[t]]);
  }
  std::sort(drawn.begin(), drawn.end(), before);
  std::vector<Cube> splitters;
  splitters.reserve(kGroups - 1);
  for (size_t b = 1; b < kGroups; ++b)
    splitters.push_back(drawn[b * kDrawn]);

  const unsigned part_workers =
      static_cast<unsigned>(std::min<size_t>(workers, parts.size()));
  std::vector<std::vector<uint8_t>> group_of(parts.size());
  std::vector<size_t> cursor(parts.size() * kGroups, 0);
  cubicalripser::parallel_blocks(
      parts.size(), part_workers, [&](unsigned, size_t begin, size_t end) {
        for (size_t t = begin; t < end; ++t) {
          const std::vector<Cube> &part = *parts[t];
          std::vector<uint8_t> &groups = group_of[t];
          groups.resize(part.size());
          size_t *const count = cursor.data() + t * kGroups;
          for (size_t i = 0; i < part.size(); ++i) {
            const size_t b = static_cast<size_t>(
                std::upper_bound(splitters.begin(), splitters.end(), part[i], before) -
                splitters.begin());
            groups[i] = static_cast<uint8_t>(b);
            ++count[b];
          }
        }
      });
  std::vector<size_t> group_start(kGroups + 1);
  size_t offset = 0;
  for (size_t b = 0; b < kGroups; ++b) {
    group_start[b] = offset;
    for (size_t t = 0; t < parts.size(); ++t) {
      size_t &c = cursor[t * kGroups + b];
      const size_t count = c;
      c = offset;
      offset += count;
    }
  }
  group_start[kGroups] = n;
  out.resize(n);
  Cube *const dst = out.data();
  cubicalripser::parallel_blocks(
      parts.size(), part_workers, [&, dst](unsigned, size_t begin, size_t end) {
        for (size_t t = begin; t < end; ++t) {
          std::vector<Cube> &part = *parts[t];
          const std::vector<uint8_t> &groups = group_of[t];
          size_t *const at = cursor.data() + t * kGroups;
          for (size_t i = 0; i < part.size(); ++i)
            dst[at[groups[i]]++] = part[i];
          std::vector<Cube>().swap(part);
          std::vector<uint8_t>().swap(group_of[t]);
        }
      });
  std::atomic<size_t> next{0};
  cubicalripser::parallel_blocks(
      workers, workers, [&, dst](unsigned, size_t, size_t) {
        for (;;) {
          const size_t b = next.fetch_add(1);
          if (b >= kGroups)
            break;
          std::sort(dst + group_start[b], dst + group_start[b + 1], before);
        }
      });
}

// The root of x in a forest that changes only as here, by pointing a cell at
// its root: safe on all threads at once.
inline uint32_t fixed_root(std::atomic<uint32_t> *up, uint32_t x) {
  uint32_t r = x;
  for (uint32_t next; (next = up[r].load(std::memory_order_relaxed)) != r;)
    r = next;
  while (x != r) {
    const uint32_t next = up[x].load(std::memory_order_relaxed);
    up[x].store(r, std::memory_order_relaxed);
    x = next;
  }
  return r;
}

// Marks a root entry in parent / top_parent that holds a compact critical rank
// directly (used when padded < kRootTag so bit 31 is never part of a position).
constexpr uint32_t kRootTag = 0x80000000u;

// Same as fixed_root, but roots carry (rank | kRootTag).  Both loops stop on
// the tag bit so concurrent path compression never indexes a tagged value.
inline uint32_t fixed_root_tagged(std::atomic<uint32_t> *up, uint32_t x) {
  uint32_t r = x, v;
  while (((v = up[r].load(std::memory_order_relaxed)) & kRootTag) == 0u)
    r = v;
  for (uint32_t next;
       ((next = up[x].load(std::memory_order_relaxed)) & kRootTag) == 0u;
       x = next) {
    up[x].store(v, std::memory_order_relaxed);
  }
  return v & ~kRootTag;
}

// The root of x in a union-find on one thread.
inline uint32_t root_of(uint32_t *up, uint32_t x) {
  while (up[x] != x) {
    up[x] = up[up[x]];
    x = up[x];
  }
  return x;
}

// Prints the time since the last call under --verbose.
class Lap {
public:
  explicit Lap(bool on) : on_(on), last_(std::chrono::steady_clock::now()) {}
  void operator()(const char *what) {
    if (!on_)
      return;
    const auto now = std::chrono::steady_clock::now();
    std::cout << "#   " << what << ": "
              << std::chrono::duration_cast<std::chrono::microseconds>(now - last_).count() / 1000.0
              << " ms" << std::endl;
    last_ = now;
  }

private:
  bool on_;
  std::chrono::steady_clock::time_point last_;
};

// Rows in apparent pairs that are replaced in a column before the reduction,
// once it has a critical row to start with (CRIPSER_EXPAND overrides it).
uint32_t expansion_budget() {
  static const uint32_t budget = [] {
    const char *raw = std::getenv("CRIPSER_EXPAND");
    if (raw == nullptr)
      return uint32_t{256};
    const long parsed = std::strtol(raw, nullptr, 10);
    return parsed > 0 ? static_cast<uint32_t>(std::min<long>(parsed, 1L << 30)) : uint32_t{0};
  }();
  return budget;
}

} // namespace

struct CriticalPairs::Impl {
  DenseCubicalGrids &g;
  std::vector<WritePairs> *const pairs;
  const Config &config;
  const int maxdim;
  // Where the pairs go as cells, in the reversed order (see the second
  // constructor); null otherwise.
  std::vector<CellPair> *const cells_out;
  // Every Cube here holds its packed index XORed with this: 0, or kReversed
  // in the reversed order.
  const uint64_t reversal;
  const uint8_t top; // the grid's dimension: 3 or 4
  const uint8_t periodic;
  const std::vector<CellTables> tables; // by CellTables' `ends`
  const CellTables &tb; // away from the ends
  const double *const base;
  int64_t stride[4];
  size_t padded; // at least the length of the padded array
  std::array<int64_t, 18> dir_delta{};
  static_assert(sizeof(std::atomic<uint8_t>) == 1,
                "compact direction arrays require lock-free 1-byte atomics");

  // Apparent pairs among the cells of dimension 1 to pair_dim.  For
  // k == 1 and k == top - 1 (at most 4 types), up[k] packs both masks into
  // one byte per position (low nibble: paired with a cofacet, or merging in
  // build_forest; high nibble: paired with a facet).  In 4D, k == 2 has 6
  // types and uses up[2] and down[2] as separate bytes.
  uint8_t pair_dim = 0;
  Mask up[5], down[5];
  bool is_packed_mask(uint8_t k) const { return k == 1 || k + 1 == top; }
  // Critical cells of the listed dimensions from 1, in column order.
  bool listed[5] = {false, false, false, false, false};
  std::vector<Cube> critical[5];

  // On large full-rank volumes, vertex_dir[v] holds a 1-byte step code into
  // dir_delta for a vertex paired with an edge (or 0 otherwise) during scan()
  // and sort; small, thin or H_0-only inputs write parent[v] directly.
  std::unique_ptr<uint8_t[]> vertex_dir;
  std::unique_ptr<std::atomic<uint32_t>[]> parent;
  std::vector<uint32_t> critical_vertices;
  uint64_t present = 0;    // vertices below the threshold
  uint32_t first_root = 0; // the root joint_pairs.cpp reports for one component

  // During scan(), top_dir[t] holds a 1-byte step code into dir_delta for a
  // top cell paired with a facet, or 0 otherwise.  build_forest() expands it
  // into top_parent[t] after dimension0() has freed parent, and immediately
  // frees top_dir.
  std::unique_ptr<std::atomic<uint8_t>[]> top_dir;
  std::unique_ptr<std::atomic<uint32_t>[]> top_parent;
  std::vector<uint32_t> critical_tops;
  // For each critical facet of the top cells, the top cell its column pairs
  // it with (kNoCell when the column is zero).
  std::vector<uint32_t> top_pivot;
  // The roots of components of top cells that never meet the outside: with
  // every axis periodic, the class of the torus.
  std::vector<uint32_t> closed_tops;
  bool forest_built = false;

  std::vector<Cube> columns; // of the dimension being reduced
  // After a reduction, for each critical cell of the dimension above (by its
  // place in the list) the column it is the pivot of, or kNoCell.
  std::unique_ptr<std::atomic<uint32_t>[]> owner;
  size_t owner_size = 0;

  // Stashed H_2 pivots computed alongside H_1 by reduce_4d_split(): for each
  // critical square s, its paired critical 3-facet rank, kNoCell if essential
  // in H_2, or kClearedByH1 if paired with an edge in H_1.
  static constexpr uint32_t kClearedByH1 = kNoCell - 1u;
  std::vector<uint32_t> h2_low;
  bool h2_ready = false;

  std::vector<Cube> *const creators_dim2;

  Impl(DenseCubicalGrids &grid, std::vector<WritePairs> *out, std::vector<CellPair> *cells,
       int maxdim, std::vector<Cube> *creators2 = nullptr)
      : g(grid), pairs(out), config(*grid.config), maxdim(maxdim), cells_out(cells),
        reversal(cells != nullptr ? kReversed : 0), top(grid.dim),
        periodic(static_cast<uint8_t>(config.periodic & ((1u << grid.dim) - 1u))),
        tables(make_tables(grid, periodic, cells != nullptr)), tb(tables[0]),
        base(grid.dense->data()), creators_dim2(creators2) {
    for (int a = 0; a < 4; ++a)
      stride[a] = grid.stride(a);
    padded = static_cast<size_t>(g.ax + 2) * static_cast<size_t>(stride[0]);
    const uint32_t length[4] = {g.ax, g.ay, g.az, g.aw};
    dir_delta.fill(0);
    for (int a = 0; a < 4; ++a) {
      dir_delta[2 + 4 * a + 0] = stride[a];
      dir_delta[2 + 4 * a + 1] = -stride[a];
      dir_delta[2 + 4 * a + 2] = (static_cast<int64_t>(length[a]) - 1) * stride[a];
      dir_delta[2 + 4 * a + 3] = -(static_cast<int64_t>(length[a]) - 1) * stride[a];
    }
  }

  static uint8_t vertex_step_code(uint8_t axis, int64_t e_delta, uint8_t first, uint8_t last) {
    const unsigned sub = e_delta == 0 ? (((last >> axis) & 1u) != 0u ? 3u : 0u)
                                      : (((first >> axis) & 1u) != 0u ? 2u : 1u);
    return static_cast<uint8_t>(2u + 4u * axis + sub);
  }

  static std::vector<CellTables> make_tables(const DenseCubicalGrids &g, uint8_t periodic,
                                             bool reversed) {
    std::vector<CellTables> out;
    out.reserve(static_cast<size_t>(periodic) + 1);
    for (unsigned ends = 0; ends <= periodic; ++ends)
      out.emplace_back(g, static_cast<uint8_t>(ends), reversed);
    return out;
  }

  // The cell with its packed index, and back.
  Cube plain(const Cube &c) const { return Cube(c.birth, c.index ^ reversal); }

  std::array<uint32_t, 4> coordinates(uint32_t position) const {
    std::array<uint32_t, 4> c{0, 0, 0, 0};
    uint64_t rest = position;
    for (int a = 0; a < top; ++a) {
      c[a] = static_cast<uint32_t>(rest / static_cast<uint64_t>(stride[a])) - 1u;
      rest %= static_cast<uint64_t>(stride[a]);
    }
    return c;
  }

  // The index of the vertex or top cell there.
  uint64_t index_at(uint32_t position) const {
    const auto c = coordinates(position);
    return Cube::pack(c[0], c[1], c[2], c[3], 0) ^ reversal;
  }

  uint32_t position(const Cube &cell) const {
    const Cube c = plain(cell);
    return static_cast<uint32_t>(g.cell_ptr(c.x(), c.y(), c.z(), c.w()) - base);
  }

  // The periodic axes on which a cell (with its packed index) is at the first
  // or the last coordinate.
  uint8_t first_of(const Cube &c) const {
    if (periodic == 0)
      return 0;
    return static_cast<uint8_t>(((c.x() == 0) | (c.y() == 0) << 1 | (c.z() == 0) << 2 |
                                 (c.w() == 0) << 3) & periodic);
  }
  uint8_t last_of(const Cube &c) const {
    if (periodic == 0)
      return 0;
    return static_cast<uint8_t>(((c.x() + 1 == g.ax) | (c.y() + 1 == g.ay) << 1 |
                                 (c.z() + 1 == g.az) << 2 | (c.w() + 1 == g.aw) << 3) & periodic);
  }

  // The position of the far end of an edge anchored at position a.
  uint32_t far_end(const Cube &edge, uint32_t a) const {
    const Cube e = plain(edge);
    const uint8_t m = e.m();
    const uint32_t length[4] = {g.ax, g.ay, g.az, g.aw};
    const int64_t steps = ((last_of(e) >> m) & 1) != 0 ? 1 - static_cast<int64_t>(length[m]) : 1;
    return static_cast<uint32_t>(a + steps * stride[m]);
  }

  template <bool T, bool Periodic, int Top> bool scan();
  template <bool T> bool dimension0(std::vector<Cube> *windings);
  std::vector<Cube> find_windings();
  template <bool T> void build_forest();
  template <bool T> void top_dimension();
  template <bool T> void torus_class();
  template <bool T, typename Field, typename Coef> void reduce(uint8_t dim);
  template <bool T, typename Field, typename Coef> void reduce_4d_split();
  void emit_pairs_from_low(uint8_t dim, const std::vector<Cube> &ctr,
                           const std::vector<Cube> &rows, const std::vector<uint32_t> &low);
  void emit_stashed_h2();
  void assemble(uint8_t dim);
  template <bool T> void dimension(uint8_t dim);

  static constexpr size_t kTwoPassMinCols = size_t{1} << 16;

  // The pairs one thread finds, in one of the two forms.
  struct Found {
    std::vector<WritePairs> pairs;
    std::vector<CellPair> cells;
  };
  void write_pair_at(size_t idx, uint8_t dim, const Cube &s, const Cube *t) const {
    if (cells_out != nullptr) {
      (*cells_out)[idx] = {dim, plain(s), t != nullptr ? plain(*t) : Cube()};
      return;
    }
    const auto b = g.ParentVoxel(dim, s);
    if (t == nullptr) {
      (*pairs)[idx] = WritePairs(dim, s.birth, g.threshold, b[0], b[1], b[2], b[3], NO_VOXEL,
                                 NO_VOXEL, NO_VOXEL, NO_VOXEL);
      return;
    }
    const auto d = g.ParentVoxel(static_cast<uint8_t>(dim + 1), *t);
    (*pairs)[idx] = WritePairs(dim, s.birth, t->birth, b[0], b[1], b[2], b[3], d[0], d[1], d[2],
                               d[3]);
  }
  size_t max_future_pairs(uint8_t dim, size_t owned_next) const {
    if (dim >= maxdim)
      return 0;
    size_t future = 0;
    const int last_dim = std::min<int>(maxdim, static_cast<int>(top) - 1);
    for (int k = static_cast<int>(dim) + 1; k <= last_dim; ++k) {
      const size_t sz = critical[k].size();
      if (k == static_cast<int>(dim) + 1)
        future += sz > owned_next ? (sz - owned_next) : size_t{0};
      else
        future += sz;
    }
    if (maxdim == top)
      future += forest_built ? closed_tops.size() : critical_tops.size();
    return future;
  }
  size_t reserve_and_extend_output(size_t add_count, bool is_final, size_t max_future) {
    auto grow = [add_count, is_final, max_future](auto &vec) -> size_t {
      const size_t base_idx = vec.size();
      const size_t need = base_idx + add_count;
      const size_t max_cap =
          (max_future > vec.max_size() - need) ? vec.max_size() : (need + max_future);
      if (is_final) {
        if (vec.capacity() < max_cap)
          vec.reserve(max_cap);
      } else if (vec.capacity() < need) {
        size_t cap = std::max<size_t>(vec.capacity(), 1024);
        while (cap < need)
          cap = (cap > vec.max_size() / 2) ? need : (cap * 2);
        vec.reserve(std::max(need, std::min(cap, max_cap)));
      }
      vec.resize(need);
      return base_idx;
    };
    return cells_out != nullptr ? grow(*cells_out) : grow(*pairs);
  }
  // Adds the pair of the cells s of dimension dim and t of the next one, or
  // the class of s that never dies when t is null.
  void add(Found &out, uint8_t dim, const Cube &s, const Cube *t) const {
    if (cells_out != nullptr) {
      out.cells.push_back({dim, plain(s), t != nullptr ? plain(*t) : Cube()});
      return;
    }
    const auto b = g.ParentVoxel(dim, s);
    if (t == nullptr) {
      out.pairs.emplace_back(dim, s.birth, g.threshold, b[0], b[1], b[2], b[3], NO_VOXEL,
                             NO_VOXEL, NO_VOXEL, NO_VOXEL);
      return;
    }
    const auto d = g.ParentVoxel(static_cast<uint8_t>(dim + 1), *t);
    out.pairs.emplace_back(dim, s.birth, t->birth, b[0], b[1], b[2], b[3], d[0], d[1], d[2],
                           d[3]);
  }
  void append(std::vector<Found> &found, ptrdiff_t final_extra = -1) {
    const size_t extra = final_extra > 0 ? static_cast<size_t>(final_extra) : size_t{0};
    if (cells_out != nullptr) {
      size_t add_count = 0;
      for (const Found &part : found)
        add_count += part.cells.size();
      const size_t target = cells_out->size() + add_count + extra;
      if (cells_out->capacity() < target)
        cells_out->reserve(target);
      for (Found &part : found) {
        cells_out->insert(cells_out->end(), part.cells.begin(), part.cells.end());
        std::vector<CellPair>().swap(part.cells);
      }
      return;
    }
    size_t add_count = 0;
    for (const Found &part : found)
      add_count += part.pairs.size();
    const size_t target = pairs->size() + add_count + extra;
    if (pairs->capacity() < target)
      pairs->reserve(target);
    for (Found &part : found) {
      pairs->insert(pairs->end(), part.pairs.begin(), part.pairs.end());
      std::vector<WritePairs>().swap(part.pairs);
    }
  }
};

// Marks the apparent pairs, records starting vertex/top links (or compact
// direction codes) and lists the critical cells.  False when the input is left
// to the reduction of every cell.
template <bool T, bool Periodic, int Top> bool CriticalPairs::Impl::scan() {
  const CellTables *const tabs = tables.data();
  const Cells<T, Periodic> cells(g, tabs);
  // From an edge's anchor to its far end, for an edge at a vertex, with the
  // vertex's `last`.
  auto far_step = [](const CellTables *tabs, const Neighbor &e, uint8_t last) {
    const Neighbor *f =
        tabs[Cells<T, Periodic>::last_of(e, last)].facet[1][e.type];
    return f[0].delta + f[1].delta; // that of the anchor is 0
  };
  Lap lap(config.verbose);
  const double threshold = g.threshold;
  // Pairs (k, k+1) are needed around every listed dimension.  The critical
  // cells are listed up to one dimension above the last one reduced: they
  // are the rows of that reduction.
  pair_dim = static_cast<uint8_t>(std::min(maxdim + 1, top - 1));
  for (uint8_t k = 1; k < top; ++k)
    listed[k] = k <= pair_dim;
  const bool top_pairs = pair_dim == top - 1;

  uint8_t missing_axis[4] = {};
  if (top_pairs) {
    const uint8_t fd = static_cast<uint8_t>(Top - 1);
    for (uint8_t m = 0; m < tb.types[fd]; ++m) {
      const uint8_t axes = cubical_cells::axes_of(Top == 4, fd, m);
      uint8_t a = 0;
      while (a < Top && ((axes >> a) & 1u) != 0u)
        ++a;
      missing_axis[m] = a;
    }
  }

  struct Deferred {
    uint32_t position;
    uint8_t dim;
    uint8_t bit;
  };
  struct Output {
    std::vector<Cube> cells[5];
    std::vector<uint32_t> critical_vertices, tops;
    std::vector<Deferred> deferred;
    uint64_t present = 0;
    // The first edge joint_pairs.cpp processes at a vertex of the least
    // value, and the root it leaves.
    double root_value = std::numeric_limits<double>::infinity();
    double root_edge_birth = 0;
    uint64_t root_edge_index = 0;
    uint32_t root = 0;
  };
  const size_t anchors = static_cast<size_t>(g.ax) * g.ay * g.az * g.aw;
  const bool use_vertex_dir =
      top_pairs && anchors >= (size_t{1} << 20) && padded <= 2 * anchors;
  if (use_vertex_dir)
    vertex_dir.reset(new uint8_t[padded]);
  else
    parent.reset(new std::atomic<uint32_t>[padded]);

  const unsigned workers = std::min<unsigned>(
      cubicalripser::worker_count(config.num_threads, anchors, size_t{1} << 14),
      g.ax);
  std::vector<Output> outputs(workers);

  for (uint8_t k = 1; k <= pair_dim; ++k) {
    up[k].allocate(padded);
    if (!is_packed_mask(k))
      down[k].allocate(padded);
  }
  if (top_pairs)
    top_dir.reset(new std::atomic<uint8_t>[padded]);
  {
    std::array<uint8_t *, 5> up_init{};
    std::array<uint8_t *, 5> down_init{};
    const uint8_t pd = pair_dim;
    for (uint8_t k = 1; k <= pd; ++k) {
      up_init[k] = up[k].data();
      down_init[k] = down[k].data();
    }
    std::atomic<uint8_t> *const td = top_dir.get();
    cubicalripser::parallel_blocks(
        padded, workers,
        [up_init, down_init, td, pd, top_pairs](unsigned, size_t begin, size_t end) {
          const size_t len = end - begin;
          for (uint8_t k = 1; k <= pd; ++k) {
            std::memset(up_init[k] + begin, 0, len);
            if (down_init[k] != nullptr)
              std::memset(down_init[k] + begin, 0, len);
          }
          if (top_pairs) {
            for (size_t i = begin; i < end; ++i)
              std::atomic_init(&td[i], uint8_t{0});
          }
        });
  }

  lap("allocate");
  uint8_t *const v_dirs = vertex_dir.get();
  std::atomic<uint32_t> *const parents = parent.get();
  std::atomic<uint8_t> *const top_dirs = top_dir.get();
  uint8_t *up_k[5], *down_k[5], *down_target[5];
  unsigned down_shift[5] = {};
  for (uint8_t k = 0; k < 5; ++k) {
    up_k[k] = up[k].data();
    down_k[k] = down[k].data();
    const bool packed = (k >= 1 && k <= pair_dim) && is_packed_mask(k);
    down_target[k] = packed ? up_k[k] : down_k[k];
    down_shift[k] = packed ? 4u : 0u;
  }
  const double *const origin = base;
  const int64_t s0 = stride[0], s1 = stride[1], s2 = stride[2], s3 = stride[3];

  // Blocks of x: the padded array has x as its slowest axis.  A cofacet is
  // anchored at its facet's anchor or one step back on one axis (from the
  // first slab to the last, if x is periodic), so only a block's first slab
  // marks cells of another block: those marks are kept for later.
  const bool wraps_x = Periodic && (periodic & 1) != 0;
  cubicalripser::parallel_blocks(
      static_cast<size_t>(g.ax), workers,
      [&, v_dirs, parents, top_dirs, use_vertex_dir, origin, s0, s1, s2, s3](
          unsigned worker, size_t x_begin, size_t x_end) {
        Output &out = outputs[worker];
        auto mark_down = [&](uint8_t k, uint32_t at, uint8_t type, bool foreign) {
          const uint8_t bit = static_cast<uint8_t>(1u << (type + down_shift[k]));
          if (foreign)
            out.deferred.push_back({at, k, bit});
          else
            down_target[k][at] |= bit;
        };
        for (uint32_t x = static_cast<uint32_t>(x_begin); x < x_end; ++x) {
          cubicalripser::check_interrupt(config.interrupt);
          const bool first_slab = (worker != 0 || wraps_x) && x == x_begin;
          const double *px = origin + static_cast<int64_t>(x + 1) * s0;
          for (uint32_t y = 0; y < g.ay; ++y) {
            const double *py = px + static_cast<int64_t>(y + 1) * s1;
            for (uint32_t z = 0; z < g.az; ++z) {
              const double *pz = py + static_cast<int64_t>(z + 1) * s2;
              const uint32_t w_end = (Top == 4) ? g.aw : 1u;
              for (uint32_t w = 0; w < w_end; ++w) {
                const double *p = (Top == 4) ? (pz + static_cast<int64_t>(w + 1) * s3) : pz;
                const uint32_t q = static_cast<uint32_t>(p - origin);
                const uint8_t first =
                    Periodic ? first_of(Cube(0, x, y, z, w, 0)) : uint8_t{0};
                const uint8_t last = Periodic ? last_of(Cube(0, x, y, z, w, 0)) : uint8_t{0};
                const double vb = cells.template birth_fixed<Top, 0>(p, 0);
                if (vb < threshold) {
                  ++out.present;
                  const int c = cells.template oldest_coface_at_fixed<Top, 0>(p, 0, first, vb);
                  if (!(vb > out.root_value)) {
                    double eb = vb;
                    int oldest = c;
                    if (oldest < 0)
                      oldest = cells.template oldest_coface_fixed<Top, 0>(p, 0, first, threshold, eb);
                    if (oldest < 0) {
                      if (vb < out.root_value) {
                        out.root_value = vb;
                        out.root_edge_birth = std::numeric_limits<double>::infinity();
                        out.root_edge_index = 0;
                        out.root = q;
                      }
                    } else {
                      const Neighbor &e = tabs[first].coface[0][0][oldest];
                      const uint64_t index = Cube::pack(x, y, z, w, 0) + tabs[first].coface_step[0][0][oldest];
                      if (vb < out.root_value || eb < out.root_edge_birth ||
                          (eb == out.root_edge_birth && index > out.root_edge_index)) {
                        out.root_value = vb;
                        out.root_edge_birth = eb;
                        out.root_edge_index = index;
                        // Two ends of the least value: the far end survives.
                        out.root = eb == vb ? static_cast<uint32_t>(q + e.delta +
                                                                    far_step(tabs, e, last))
                                            : q;
                      }
                    }
                  }
                  bool paired = false;
                  if (c >= 0) {
                    const Neighbor &e = tabs[first].coface[0][0][c];
                    const double *pe = p + e.delta;
                    const uint8_t ends = Cells<T, Periodic>::last_of(e, last);
                    double fb;
                    const Neighbor &f = tabs[ends].facet[1][e.type][cells.template youngest_facet_fixed<Top, 1>(
                        pe, e.type, ends, fb)];
                    if (pe + f.delta == p) {
                      paired = true;
                      if (use_vertex_dir) {
                        v_dirs[q] = vertex_step_code(e.type, e.delta, first, last);
                      } else {
                        const int64_t step =
                            f.delta == 0 ? far_step(tabs, e, last) : int64_t{0};
                        parents[q].store(static_cast<uint32_t>(q + e.delta + step),
                                         std::memory_order_relaxed);
                      }
                      mark_down(1, static_cast<uint32_t>(q + e.delta), e.type,
                                first_slab && e.across_x);
                    }
                  }
                  if (!paired) {
                    if (use_vertex_dir)
                      v_dirs[q] = 0;
                    else
                      parents[q].store(q, std::memory_order_relaxed);
                    out.critical_vertices.push_back(q);
                  }
                } else {
                  if (use_vertex_dir)
                    v_dirs[q] = 0;
                  if (!T)
                    continue; // the anchor is a vertex of every cell here
                }
                auto visit_k = [&](auto k_tag) {
                  constexpr int K = decltype(k_tag)::value;
                  constexpr bool PackedK = (K == 1 || K + 1 == Top);
                  for (uint8_t m = 0; m < tb.types[K]; ++m) {
                    if constexpr (PackedK) {
                      if ((up_k[K][q] >> (m + 4)) & 1u)
                        continue;
                    } else {
                      if ((down_k[K][q] >> m) & 1u)
                        continue;
                    }
                    const double b = cells.template birth_fixed<Top, K>(p, m);
                    if (!(b < threshold))
                      continue;
                    const int c = cells.template up_partner_fixed<Top, K>(p, m, first, last, b);
                    if (c < 0)
                      continue;
                    up_k[K][q] |= static_cast<uint8_t>(1u << m);
                    const Neighbor &cf = tabs[first].coface[K][m][c];
                    const uint32_t at = static_cast<uint32_t>(q + cf.delta);
                    if constexpr (K + 1 == Top) {
                      const uint8_t a = missing_axis[m];
                      const bool wrapped = ((first >> a) & 1u) != 0u;
                      const unsigned sub =
                          cf.delta == 0 ? (wrapped ? 2u : 1u) : (wrapped ? 3u : 0u);
                      top_dirs[at].store(static_cast<uint8_t>(2u + 4u * a + sub),
                                         std::memory_order_relaxed);
                    } else {
                      if (K < pair_dim) {
                        mark_down(static_cast<uint8_t>(K + 1), at, cf.type,
                                  first_slab && cf.across_x);
                      }
                    }
                  }
                };
                if (pair_dim >= 1) visit_k(std::integral_constant<int, 1>{});
                if (pair_dim >= 2) visit_k(std::integral_constant<int, 2>{});
                if constexpr (Top == 4) {
                  if (pair_dim >= 3) visit_k(std::integral_constant<int, 3>{});
                }
              }
            }
          }
        }
      },
      config.interrupt);
  for (Output &out : outputs) {
    for (const Deferred &d : out.deferred)
      down_target[d.dim][d.position] |= d.bit;
    std::vector<Deferred>().swap(out.deferred);
  }
  lap("apparent pairs");

  // The critical cells: below the threshold and in no pair.
  cubicalripser::parallel_blocks(
      static_cast<size_t>(g.ax), workers,
      [&, top_dirs, origin, s0, s1, s2, s3](unsigned worker, size_t x_begin, size_t x_end) {
        Output &out = outputs[worker];
        for (uint32_t x = static_cast<uint32_t>(x_begin); x < x_end; ++x) {
          cubicalripser::check_interrupt(config.interrupt);
          const double *px = origin + static_cast<int64_t>(x + 1) * s0;
          for (uint32_t y = 0; y < g.ay; ++y) {
            const double *py = px + static_cast<int64_t>(y + 1) * s1;
            for (uint32_t z = 0; z < g.az; ++z) {
              const double *pz = py + static_cast<int64_t>(z + 1) * s2;
              const uint32_t w_end = (Top == 4) ? g.aw : 1u;
              for (uint32_t w = 0; w < w_end; ++w) {
                const double *p = (Top == 4) ? (pz + static_cast<int64_t>(w + 1) * s3) : pz;
                const uint32_t q = static_cast<uint32_t>(p - origin);
                auto emit_k = [&](auto k_tag) {
                  constexpr int K = decltype(k_tag)::value;
                  constexpr bool PackedK = (K == 1 || K + 1 == Top);
                  if (!listed[K])
                    return;
                  unsigned taken;
                  if constexpr (PackedK) {
                    const unsigned raw = up_k[K][q];
                    taken = (raw | (raw >> 4)) & ((1u << tb.types[K]) - 1u);
                  } else {
                    taken = up_k[K][q] | down_k[K][q];
                  }
                  if (taken + 1u == (1u << tb.types[K]))
                    return;
                  for (uint8_t m = 0; m < tb.types[K]; ++m) {
                    if ((taken >> m) & 1u)
                      continue;
                    const double b = cells.template birth_fixed<Top, K>(p, m);
                    if (b < threshold)
                      out.cells[K].emplace_back(b, Cube::pack(x, y, z, w, m) ^ reversal);
                  }
                };
                emit_k(std::integral_constant<int, 1>{});
                emit_k(std::integral_constant<int, 2>{});
                if constexpr (Top == 4) {
                  emit_k(std::integral_constant<int, 3>{});
                }
                if (top_pairs && top_dirs[q].load(std::memory_order_relaxed) == 0 &&
                    cells.template birth_fixed<Top, Top>(p, 0) < threshold) {
                  out.tops.push_back(q);
                }
              }
            }
          }
        }
      },
      config.interrupt);
  up[1].release();
  down[1].release();

  lap("critical cells");
  // Drain worker vertex and top-cell lists into exact-capacity vectors first
  // so their excess growth capacity is freed before sorting the large Cube lists.
  critical_vertices.clear();
  critical_tops.clear();
  size_t total_cv = 0, total_tops = 0;
  for (const Output &out : outputs) {
    total_cv += out.critical_vertices.size();
    total_tops += out.tops.size();
  }
  critical_vertices.reserve(total_cv);
  critical_tops.reserve(total_tops);
  present = 0;
  const Output *least = nullptr;
  for (Output &out : outputs) {
    critical_vertices.insert(critical_vertices.end(), out.critical_vertices.begin(),
                             out.critical_vertices.end());
    std::vector<uint32_t>().swap(out.critical_vertices);
    critical_tops.insert(critical_tops.end(), out.tops.begin(), out.tops.end());
    std::vector<uint32_t>().swap(out.tops);
    present += out.present;
    if (out.present == 0)
      continue;
    if (least == nullptr || out.root_value < least->root_value ||
        (out.root_value == least->root_value &&
         (out.root_edge_birth < least->root_edge_birth ||
          (out.root_edge_birth == least->root_edge_birth &&
           out.root_edge_index > least->root_edge_index))))
      least = &out;
  }
  first_root = least != nullptr ? least->root : 0;

  // Sort listed dimensions in increasing count order so smaller worker vectors
  // release their excess capacity before the largest destination allocates.
  std::array<uint8_t, 4> sort_order{};
  size_t sort_dims = 0;
  size_t dim_counts[5] = {};
  for (uint8_t k = 1; k < top; ++k) {
    if (!listed[k])
      continue;
    for (const Output &out : outputs)
      dim_counts[k] += out.cells[k].size();
    sort_order[sort_dims++] = k;
  }
  std::sort(sort_order.begin(), sort_order.begin() + sort_dims,
            [&dim_counts](uint8_t a, uint8_t b) { return dim_counts[a] < dim_counts[b]; });
  for (size_t idx = 0; idx < sort_dims; ++idx) {
    const uint8_t k = sort_order[idx];
    std::vector<std::vector<Cube> *> parts;
    parts.reserve(outputs.size());
    for (Output &out : outputs)
      parts.push_back(&out.cells[k]);
    sort_columns(parts,
                 cubicalripser::worker_count(config.num_threads, dim_counts[k], size_t{1} << 14),
                 critical[k]);
  }
  lap("sort");
  // The reduction numbers the cells of one dimension in 31 bits.
  for (uint8_t k = 1; k < top; ++k) {
    if (critical[k].size() >= kTailFlag)
      return false;
  }
  return true;
}

// The edges asked for in the header.  A cycle is counted by its winding
// parities, bit a for its steps from one end of axis a to the other.  Such an
// edge is critical: the older edges of a cofacet of the same birth would give
// its cycle the same winding.
std::vector<Cube> CriticalPairs::Impl::find_windings() {
  const std::vector<Cube> &edges = critical[1];
  const size_t count = edges.size();
  const uint32_t length[4] = {g.ax, g.ay, g.az, g.aw};
  // The critical vertex that v hangs from, by its number, and the parity of
  // the way there.  The way can be as long as the grid, and shared by many
  // edges.  One vertex in 16, at a scattered place in each block of 16,
  // therefore keeps both for its own way once an edge has passed it: 0 before
  // that, then kKnown, the parity from bit 32 and the number.  Threads that
  // pass it at the same time write the same value.
  constexpr uint64_t kKnown = uint64_t{1} << 40;
  const bool tagged = padded < kRootTag;
  std::vector<std::atomic<uint64_t>> known((padded >> 4) + 1);
  auto climb = [&](uint32_t v, uint8_t &winding,
                   std::vector<std::pair<uint32_t, uint8_t>> &passed) {
    passed.clear();
    uint8_t way = 0;
    uint32_t root;
    for (;;) {
      const uint32_t block = v >> 4;
      if ((v & 15) == (block * 2654435769u) >> 28) {
        const uint64_t rest = known[block].load(std::memory_order_relaxed);
        if (rest != 0) {
          way ^= static_cast<uint8_t>((rest >> 32) & 15);
          root = static_cast<uint32_t>(rest);
          break;
        }
        passed.emplace_back(block, way);
      }
      const uint32_t next = parent[v].load(std::memory_order_relaxed);
      if (tagged ? ((next & kRootTag) != 0u) : (next == v)) {
        root = tagged
                   ? (next & ~kRootTag)
                   : static_cast<uint32_t>(
                         std::lower_bound(critical_vertices.begin(), critical_vertices.end(), v) -
                         critical_vertices.begin());
        break;
      }
      const int64_t step = std::abs(static_cast<int64_t>(next) - static_cast<int64_t>(v));
      for (int a = 0; a < top; ++a) {
        if (step == (static_cast<int64_t>(length[a]) - 1) * stride[a])
          way ^= static_cast<uint8_t>(1u << a);
      }
      v = next;
    }
    for (const auto &p : passed)
      known[p.first].store(kKnown | static_cast<uint64_t>(p.second ^ way) << 32 | root,
                           std::memory_order_relaxed);
    winding ^= way;
    return root;
  };
  std::vector<uint32_t> end_a(count), end_b(count);
  std::vector<uint8_t> steps(count);
  cubicalripser::parallel_blocks(
      count, cubicalripser::worker_count(config.num_threads, count, 4096),
      [&](unsigned, size_t begin, size_t end) {
        std::vector<std::pair<uint32_t, uint8_t>> passed;
        for (size_t i = begin; i < end; ++i) {
          if ((i & 0xffff) == 0)
            cubicalripser::check_interrupt(config.interrupt);
          const uint32_t a = position(edges[i]);
          const Cube e = plain(edges[i]);
          uint8_t winding = static_cast<uint8_t>(last_of(e) & (1u << e.m()));
          end_a[i] = climb(a, winding, passed);
          end_b[i] = climb(far_end(edges[i], a), winding, passed);
          steps[i] = winding;
        }
      },
      config.interrupt);

  std::vector<uint32_t> up_(critical_vertices.size());
  std::iota(up_.begin(), up_.end(), 0u);
  std::vector<uint8_t> parity(up_.size(), 0), rank(up_.size(), 0);
  uint8_t basis[4] = {0, 0, 0, 0};
  std::vector<Cube> found;
  for (size_t i = count; i-- > 0 && found.size() < top;) { // increasing birth
    uint8_t pa = 0, pb = 0;
    uint32_t ra = uf_find_parity(up_, parity, end_a[i], pa);
    uint32_t rb = uf_find_parity(up_, parity, end_b[i], pb);
    const uint8_t winding = static_cast<uint8_t>(pa ^ pb ^ steps[i]);
    if (ra == rb) {
      if (add_to_basis(basis, top, winding))
        found.push_back(plain(edges[i]));
      continue;
    }
    if (rank[ra] < rank[rb])
      std::swap(ra, rb);
    up_[rb] = ra;
    parity[rb] = winding;
    rank[ra] = static_cast<uint8_t>(rank[ra] + (rank[ra] == rank[rb] ? 1 : 0));
  }
  return found;
}

template <bool T> bool CriticalPairs::Impl::dimension0(std::vector<Cube> *windings) {
  const bool scanned =
      top == 4 ? (periodic != 0 ? scan<T, true, 4>() : scan<T, false, 4>())
               : (periodic != 0 ? scan<T, true, 3>() : scan<T, false, 3>());
  if (!scanned)
    return false;
  const Cells<T> cells(g, tables.data());
  const bool tag_roots = padded < kRootTag;
  const size_t vertex_count = critical_vertices.size();
  const unsigned vertex_workers =
      cubicalripser::worker_count(config.num_threads, vertex_count, 4096);
  const bool need_parent = !critical[1].empty() || windings != nullptr;
  if (vertex_dir) {
    if (need_parent) {
      const size_t anchors = static_cast<size_t>(g.ax) * g.ay * g.az * g.aw;
      const unsigned decode_workers = std::min<unsigned>(
          cubicalripser::worker_count(config.num_threads, anchors, size_t{1} << 14),
          g.ax);
      parent.reset(new std::atomic<uint32_t>[padded]);
      std::atomic<uint32_t> *const hang = parent.get();
      const uint8_t *const vd = vertex_dir.get();
      const int64_t *const deltas = dir_delta.data();
      const int64_t s0 = stride[0], s1 = stride[1], s2 = stride[2], s3 = stride[3];
      const uint32_t w_end = (top == 4) ? g.aw : 1u;
      cubicalripser::parallel_blocks(
          static_cast<size_t>(g.ax), decode_workers,
          [&, hang, vd, deltas, s0, s1, s2, s3, w_end](unsigned, size_t x_begin, size_t x_end) {
            for (uint32_t x = static_cast<uint32_t>(x_begin); x < x_end; ++x) {
              cubicalripser::check_interrupt(config.interrupt);
              const size_t qx = static_cast<size_t>(x + 1) * static_cast<size_t>(s0);
              for (uint32_t y = 0; y < g.ay; ++y) {
                const size_t qy = qx + static_cast<size_t>(y + 1) * static_cast<size_t>(s1);
                for (uint32_t z = 0; z < g.az; ++z) {
                  const size_t qz = qy + static_cast<size_t>(z + 1) * static_cast<size_t>(s2);
                  if (top == 4) {
                    for (uint32_t w = 0; w < w_end; ++w) {
                      const size_t q = qz + static_cast<size_t>(w + 1) * static_cast<size_t>(s3);
                      const uint8_t code = vd[q];
                      if (code >= 2) {
                        hang[q].store(
                            static_cast<uint32_t>(static_cast<int64_t>(q) + deltas[code]),
                            std::memory_order_relaxed);
                      }
                    }
                  } else {
                    const uint8_t code = vd[qz];
                    if (code >= 2) {
                      hang[qz].store(
                          static_cast<uint32_t>(static_cast<int64_t>(qz) + deltas[code]),
                          std::memory_order_relaxed);
                    }
                  }
                }
              }
            }
          },
          config.interrupt);
      vertex_dir.reset();
      const uint32_t *const cv = critical_vertices.data();
      cubicalripser::parallel_blocks(
          vertex_count, vertex_workers, [hang, cv, tag_roots](unsigned, size_t begin, size_t end) {
            for (size_t v = begin; v < end; ++v) {
              const uint32_t pos = cv[v];
              hang[pos].store(tag_roots ? (static_cast<uint32_t>(v) | kRootTag) : pos,
                              std::memory_order_relaxed);
            }
          });
    } else {
      vertex_dir.reset();
    }
  } else if (tag_roots && need_parent) {
    // Tag critical roots with their compact rank before find_windings (which
    // must not compress paths) and dimension 0 root lookups.
    std::atomic<uint32_t> *const hang = parent.get();
    const uint32_t *const cv = critical_vertices.data();
    cubicalripser::parallel_blocks(
        vertex_count, vertex_workers, [hang, cv](unsigned, size_t begin, size_t end) {
          for (size_t v = begin; v < end; ++v)
            hang[cv[v]].store(static_cast<uint32_t>(v) | kRootTag, std::memory_order_relaxed);
        });
  }
  if (windings != nullptr)
    *windings = find_windings();
  Lap lap(config.verbose);
  std::vector<Cube> &edges = critical[1];
  // The voxel reported for a vertex whose value, or that of an edge at it,
  // is `value`.
  auto voxel = [this](uint32_t v, double value) {
    const auto c = coordinates(v);
    return T ? g.ParentVoxel(0, Cube(value, c[0], c[1], c[2], c[3], 0)) : c;
  };

  // Only critical vertices are ever roots, so the union-find is one over
  // them, numbered by their place in critical_vertices: an edge joins the
  // critical vertices its two ends hang from, found here on all threads.
  const size_t edge_count = edges.size();
  std::vector<uint32_t> end_a(edge_count), end_b(edge_count);
  {
    std::atomic<uint32_t> *const hang = parent.get();
    const std::vector<uint32_t> &numbered = critical_vertices;
    auto number = [&numbered](uint32_t v) {
      return static_cast<uint32_t>(std::lower_bound(numbered.begin(), numbered.end(), v) -
                                   numbered.begin());
    };
    cubicalripser::parallel_blocks(
        edge_count, cubicalripser::worker_count(config.num_threads, edge_count, 4096),
        [&, hang, tag_roots](unsigned, size_t begin, size_t end) {
          for (size_t i = begin; i < end; ++i) {
            const uint32_t a = position(edges[i]);
            const uint32_t b = far_end(edges[i], a);
            if (tag_roots) {
              end_a[i] = fixed_root_tagged(hang, a);
              end_b[i] = fixed_root_tagged(hang, b);
            } else {
              end_a[i] = number(fixed_root(hang, a));
              end_b[i] = number(fixed_root(hang, b));
            }
          }
        });
  }
  if (top == 3 && top_dir)
    top_parent = std::move(parent);
  else
    parent.reset();
  std::vector<double> born(vertex_count);
  std::vector<uint32_t> up_(vertex_count);
  cubicalripser::parallel_blocks(
      vertex_count, vertex_workers, [&](unsigned, size_t begin, size_t end) {
        for (size_t v = begin; v < end; ++v) {
          born[v] = cells.birth(base + critical_vertices[v], 0, 0);
          up_[v] = static_cast<uint32_t>(v);
        }
      });
  lap("ends of the critical edges");

  uint64_t merges = 0;
  for (size_t i = edge_count; i-- > 0;) { // increasing birth
    if ((i & 0xfffff) == 0)
      cubicalripser::check_interrupt(config.interrupt);
    const uint32_t ra = root_of(up_.data(), end_a[i]);
    const uint32_t rb = root_of(up_.data(), end_b[i]);
    if (ra == rb)
      continue;
    // The younger root dies and, as in joint_pairs.cpp, the root on the
    // side of the edge's anchor when both were born together.
    const bool a_dies = born[ra] >= born[rb];
    const uint32_t dying = a_dies ? ra : rb;
    up_[dying] = a_dies ? rb : ra;
    ++merges;
    Cube &e = edges[i];
    const double birth = born[dying];
    const double death = e.birth;
    if (birth != death && cells_out == nullptr) {
      // The death is located at the end of the edge with the larger value,
      // the far end at a tie.
      const uint32_t a = position(e);
      const uint32_t b = far_end(e, a);
      const uint32_t at = cells.birth(base + a, 0, 0) > cells.birth(base + b, 0, 0) ? a : b;
      const auto bv = voxel(critical_vertices[dying], birth);
      const auto dv = voxel(at, death);
      pairs->emplace_back(0, birth, death, bv[0], bv[1], bv[2], bv[3], dv[0],
                          dv[1], dv[2], dv[3]);
    }
    e.index = NONE; // the edge is not a column of dimension 1
  }
  std::vector<uint32_t>().swap(end_a);
  std::vector<uint32_t>().swap(end_b);
  std::vector<double>().swap(born);

  // The components left never die.  joint_pairs.cpp reports a single one at
  // the root left by the first merge that involves a vertex of the least
  // value, and several by increasing packed index of their roots.
  auto essential = [&](uint32_t root) {
    const double birth = cells.birth(base + root, 0, 0);
    const auto bv = voxel(root, birth);
    pairs->emplace_back(0, birth, g.threshold, bv[0], bv[1], bv[2], bv[3],
                        NO_VOXEL, NO_VOXEL, NO_VOXEL, NO_VOXEL);
  };
  const uint64_t components = vertex_count - merges;
  if (cells_out != nullptr) {
    // Without the pairs of H_0.
  } else if (components == 1) {
    essential(present > 1 ? first_root : critical_vertices[root_of(up_.data(), 0)]);
  } else if (components > 1) {
    std::vector<std::pair<uint64_t, uint32_t>> roots;
    roots.reserve(static_cast<size_t>(components));
    for (size_t v = 0; v < vertex_count; ++v) {
      if (up_[v] == v)
        roots.emplace_back(index_at(critical_vertices[v]), critical_vertices[v]);
    }
    std::sort(roots.begin(), roots.end());
    for (const auto &root : roots)
      essential(root.second);
  }
  lap("union-find");
  std::vector<uint32_t>().swap(critical_vertices);

  columns.clear();
  if (maxdim > 0) {
    edges.erase(std::remove_if(edges.begin(), edges.end(),
                               [](const Cube &e) { return e.index == NONE; }),
                edges.end());
    columns.swap(edges);
  }
  std::vector<Cube>().swap(edges);
  return true;
}

// The union-find of the top cells over their critical facets.
template <bool T> void CriticalPairs::Impl::build_forest() {
  if (forest_built)
    return;
  forest_built = true;
  Lap lap(config.verbose);
  const Cells<T> cells(g, tables.data());
  const uint8_t fd = static_cast<uint8_t>(top - 1);
  const std::vector<Cube> &cols = critical[fd];
  const size_t count = cols.size();

  // As in dimension 0: only critical top cells and the outside are ever
  // roots.  They are numbered by their place in critical_tops, the outside
  // after them, and the two a facet joins are found on all threads.
  const uint32_t outside = static_cast<uint32_t>(critical_tops.size());
  if (count == 0) {
    top_dir.reset();
    top_parent.reset();
    closed_tops.insert(closed_tops.end(), critical_tops.begin(), critical_tops.end());
    std::vector<uint32_t>().swap(critical_tops);
    lap("top cells' union-find");
    return;
  }
  const bool tag_roots = padded < kRootTag;
  const unsigned decode_workers =
      cubicalripser::worker_count(config.num_threads, padded, size_t{1} << 16);
  if (!top_parent)
    top_parent.reset(new std::atomic<uint32_t>[padded]);
  {
    std::atomic<uint32_t> *const hang = top_parent.get();
    const std::atomic<uint8_t> *const td = top_dir.get();
    const int64_t *const deltas = dir_delta.data();
    const uint32_t outside_val = tag_roots ? (outside | kRootTag) : kOutside;
    cubicalripser::parallel_blocks(
        padded, decode_workers,
        [this, hang, td, deltas, outside_val](unsigned, size_t begin, size_t end) {
          for (size_t i = begin; i < end; ++i) {
            if ((i & 0x3ffffu) == 0u)
              cubicalripser::check_interrupt(config.interrupt);
            const uint8_t code = td[i].load(std::memory_order_relaxed);
            hang[i].store(
                code >= 2 ? static_cast<uint32_t>(static_cast<int64_t>(i) + deltas[code])
                          : outside_val,
                std::memory_order_relaxed);
          }
        },
        config.interrupt);
  }
  top_dir.reset();

  std::vector<double> born(outside);
  std::vector<uint64_t> index(outside);
  std::vector<uint32_t> up_(static_cast<size_t>(outside) + 1);
  std::vector<uint32_t> end0(count), end1(count), at(count);
  {
    std::atomic<uint32_t> *const hang = top_parent.get();
    const std::vector<uint32_t> &numbered = critical_tops;
    cubicalripser::parallel_blocks(
        outside, cubicalripser::worker_count(config.num_threads, outside, 4096),
        [&, hang, tag_roots](unsigned, size_t begin, size_t end) {
          for (size_t t = begin; t < end; ++t) {
            const uint32_t pos = critical_tops[t];
            hang[pos].store(tag_roots ? (static_cast<uint32_t>(t) | kRootTag) : pos,
                            std::memory_order_relaxed);
            born[t] = cells.birth(base + pos, top, 0);
            index[t] = index_at(pos);
            up_[t] = static_cast<uint32_t>(t);
          }
        });
    up_[outside] = outside;
    cubicalripser::parallel_blocks(
        count, cubicalripser::worker_count(config.num_threads, count, 4096),
        [&, hang, tag_roots](unsigned, size_t begin, size_t end) {
          for (size_t i = begin; i < end; ++i) {
            const Cube s = plain(cols[i]);
            const double *p = g.cell_ptr(s.x(), s.y(), s.z(), s.w());
            const Neighbor *c = tables[first_of(s)].coface[fd][s.m()];
            uint32_t ends[2];
            for (int j = 0; j < 2; ++j) {
              // A top cell at or above the threshold, as one in the padding,
              // leads outside.
              const uint32_t start = static_cast<uint32_t>(p + c[j].delta - base);
              if (tag_roots) {
                ends[j] = fixed_root_tagged(hang, start);
              } else {
                const uint32_t r = fixed_root(hang, start);
                ends[j] = r == kOutside
                              ? outside
                              : static_cast<uint32_t>(
                                    std::lower_bound(numbered.begin(), numbered.end(), r) -
                                    numbered.begin());
              }
            }
            end0[i] = ends[0];
            end1[i] = ends[1];
            at[i] = static_cast<uint32_t>(p - base);
          }
        });
  }
  top_parent.reset();
  lap("ends of the critical facets");

  uint8_t *const merging = up[fd].data();
  constexpr size_t kAhead = 16;
  for (size_t i = 0; i < count; ++i) { // decreasing birth
    if ((i & 0xfffff) == 0)
      cubicalripser::check_interrupt(config.interrupt);
    if (i + kAhead < count)
      prefetch(merging + at[i + kAhead]);
    const uint32_t r[2] = {root_of(up_.data(), end0[i]), root_of(up_.data(), end1[i])};
    if (r[0] == r[1]) {
      end0[i] = kNoCell;
      continue;
    }
    // The pivot is the root that comes first: the older one and, of two
    // born together, the one of larger index.
    int dying;
    if (r[0] == outside) {
      dying = 1;
    } else if (r[1] == outside) {
      dying = 0;
    } else {
      const double b0 = born[r[0]];
      const double b1 = born[r[1]];
      dying = b0 != b1 ? (b0 < b1 ? 0 : 1) : (index[r[0]] > index[r[1]] ? 0 : 1);
    }
    up_[r[dying]] = r[1 - dying];
    end0[i] = critical_tops[r[dying]];
    merging[at[i]] |= static_cast<uint8_t>(1u << plain(cols[i]).m());
  }
  std::vector<uint32_t>().swap(end1);
  std::vector<uint32_t>().swap(at);
  for (uint32_t t = 0; t < outside; ++t) {
    if (up_[t] == t)
      closed_tops.push_back(critical_tops[t]);
  }
  std::vector<uint32_t>().swap(critical_tops);
  if (maxdim >= top - 1)
    top_pivot.swap(end0);
  else
    std::vector<uint32_t>().swap(end0);
  lap("top cells' union-find");
}

// The pairs of the top dimension, from the forest and the pivots of the
// dimension below.
template <bool T> void CriticalPairs::Impl::top_dimension() {
  build_forest<T>();
  Lap lap(config.verbose);
  const Cells<T> cells(g, tables.data());
  const uint8_t fd = static_cast<uint8_t>(top - 1);
  const std::vector<Cube> &cols = critical[fd];
  if (config.verbose) {
    std::cout << "# critical cells: " << cols.size() << std::endl;
  }
  const unsigned workers =
      cubicalripser::worker_count(config.num_threads, cols.size(), 4096);
  const size_t extra = maxdim == top ? closed_tops.size() : size_t{0};
  if (cols.size() >= kTwoPassMinCols) {
    const size_t n_words = (cols.size() + 63) / 64;
    std::vector<uint64_t> emit_bits(n_words, 0);
    std::vector<size_t> counts(workers, 0);
    cubicalripser::parallel_blocks(
        n_words, workers,
        [&](unsigned worker, size_t w_begin, size_t w_end) {
          size_t cnt = 0;
          for (size_t w_idx = w_begin; w_idx < w_end; ++w_idx) {
            if ((w_idx & 0xfffu) == 0u)
              cubicalripser::check_interrupt(config.interrupt);
            const size_t base_i = w_idx << 6;
            const size_t lim = std::min<size_t>(64, cols.size() - base_i);
            uint64_t mask = 0;
            for (size_t b = 0; b < lim; ++b) {
              const size_t i = base_i + b;
              const Cube &s = cols[i];
              if (top_pivot[i] != kNoCell) {
                const double death = cells.birth(base + top_pivot[i], top, 0);
                if (s.birth != death)
                  mask |= uint64_t{1} << b;
              } else if (!owner || owner[i].load(std::memory_order_relaxed) == kNoCell) {
                mask |= uint64_t{1} << b;
              }
            }
            emit_bits[w_idx] = mask;
            if (mask != 0) {
              for (uint64_t tmp = mask; tmp != 0; tmp &= tmp - 1)
                ++cnt;
            }
          }
          counts[worker] = cnt;
        },
        config.interrupt);
    std::vector<size_t> offsets(workers + 1, 0);
    for (unsigned w = 0; w < workers; ++w)
      offsets[w + 1] = offsets[w] + counts[w];
    const size_t base_idx = reserve_and_extend_output(offsets[workers], true, extra);
    if (offsets[workers] != 0) {
      cubicalripser::parallel_blocks(
          n_words, workers,
          [&](unsigned worker, size_t w_begin, size_t w_end) {
            size_t cursor = base_idx + offsets[worker];
            for (size_t w_idx = w_begin; w_idx < w_end; ++w_idx) {
              if ((w_idx & 0xfffu) == 0u)
                cubicalripser::check_interrupt(config.interrupt);
              uint64_t mask = emit_bits[w_idx];
              const size_t base_i = w_idx << 6;
              while (mask != 0) {
                const unsigned b = lowest_bit(mask);
                mask &= mask - 1;
                const size_t i = base_i + b;
                const Cube &s = cols[i];
                if (top_pivot[i] != kNoCell) {
                  const double death = cells.birth(base + top_pivot[i], top, 0);
                  const Cube t(death, index_at(top_pivot[i]));
                  write_pair_at(cursor++, fd, s, &t);
                } else {
                  write_pair_at(cursor++, fd, s, nullptr);
                }
              }
            }
          },
          config.interrupt);
    }
    owner.reset();
    std::vector<uint32_t>().swap(top_pivot);
    std::vector<Cube>().swap(critical[fd]);
  } else {
    std::vector<Found> found(workers);
    cubicalripser::parallel_blocks(
        cols.size(), workers, [&](unsigned worker, size_t begin, size_t end) {
          Found &out = found[worker];
          for (size_t i = begin; i < end; ++i) {
            const Cube &s = cols[i];
            if (top_pivot[i] != kNoCell) {
              const double death = cells.birth(base + top_pivot[i], top, 0);
              if (s.birth != death) {
                const Cube t(death, index_at(top_pivot[i]));
                add(out, fd, s, &t);
              }
            } else if (!owner || owner[i].load(std::memory_order_relaxed) == kNoCell) {
              // A zero column that the dimension below did not clear.
              add(out, fd, s, nullptr);
            }
          }
        });
    owner.reset();
    std::vector<uint32_t>().swap(top_pivot);
    std::vector<Cube>().swap(critical[fd]);
    append(found, static_cast<ptrdiff_t>(extra));
  }
  lap("pairs");
}

// The dimension of the grid, which has a class when every axis is periodic:
// the sum of all top cells, born with the last of them.
template <bool T> void CriticalPairs::Impl::torus_class() {
  build_forest<T>();
  const Cells<T> cells(g, tables.data());
  std::vector<Found> found(1);
  for (const uint32_t t : closed_tops)
    add(found[0], top, Cube(cells.birth(base + t, top, 0), index_at(t)), nullptr);
  append(found, 0);
}

// The columns of dimension dim: its critical cells that the last reduction
// did not pair.
void CriticalPairs::Impl::assemble(uint8_t dim) {
  std::vector<Cube> &cells = critical[dim];
  if (owner) {
    size_t kept = 0;
    for (size_t r = 0; r < cells.size(); ++r) {
      if (owner[r].load(std::memory_order_relaxed) == kNoCell)
        cells[kept++] = cells[r];
    }
    cells.resize(kept);
    owner.reset();
  }
  columns.clear();
  columns.swap(cells);
  std::vector<Cube>().swap(cells);
  if (creators_dim2 != nullptr && dim == 2) {
    creators_dim2->resize(columns.size());
    for (size_t i = 0; i < columns.size(); ++i)
      (*creators_dim2)[i] = plain(columns[i]);
  }
}

// The reduction of ComputePairs::reduce_columns over the critical cells.
//
// A row is named by its place in critical[dim + 1], the columns of the next
// dimension: the pivot of a column is its row of the largest number.  Every
// column is first written over the critical rows alone (see the top of the
// file).  The reduction then runs on all threads as in Morozov and Nigmetov,
// "Towards lockfree persistent homology" (SPAA 2020): a thread adds to its
// column the stored column that owns its pivot while that column is an
// earlier one, takes the pivot when nobody owns it, and takes it from a later
// column otherwise, whose reduction it then continues.  Stored columns are
// never changed, only replaced, so each addition is of a sum of the earlier
// columns, and at the end the pivots are those of the reduction in order.
// Over F_p every addition is multiplied by the factor that cancels the pivot.
template <bool T, typename Field, typename Coef>
void CriticalPairs::Impl::reduce(uint8_t dim) {
  const Cells<T> cells(g, tables.data());
  Lap lap(config.verbose);
  const std::vector<Cube> &ctr = columns;
  const size_t ctl_size = ctr.size();
  const uint8_t rd = static_cast<uint8_t>(dim + 1); // the rows' dimension
  const std::vector<Cube> &rows = critical[rd];
  if (ctl_size >= kNoCell || rows.size() >= kTailFlag) {
    throw std::length_error("too many cells to reduce (at most 2^31 - 1 per dimension)");
  }
  const double threshold = g.threshold;
  const bool packed_rd = is_packed_mask(rd);
  const unsigned rd_down_shift = packed_rd ? 4u : 0u;
  const uint8_t *const row_up = up[rd].data();
  const uint8_t *const row_down = packed_rd ? up[rd].data() : down[rd].data();
  const double *const origin = base;

  // The cofacets of a cell that can be pivots, in the order of the coface
  // table.  Sets has_apparent if any emitted coface is marked in row_down.
  auto coboundary = [&, row_up, row_down, rd_down_shift, origin](const Cube &cell,
                                                                 CachedColumn &out,
                                                                 bool &has_apparent) {
    out.clear();
    has_apparent = false;
    const Cube at = plain(cell);
    const uint8_t m = at.m();
    const double *p = g.cell_ptr(at.x(), at.y(), at.z(), at.w());
    const CellTables &around = tables[first_of(at)];
    const Neighbor *c = around.coface[dim][m];
    const uint64_t *step = around.coface_step[dim][m];
    const int count = around.coface_count[dim][m];
    for (int i = 0; i < count; ++i) {
      const double *pc = p + c[i].delta;
      const size_t off = static_cast<size_t>(pc - origin);
      const uint8_t bit = static_cast<uint8_t>(1u << c[i].type);
      if (row_up[off] & bit)
        continue;
      const double b = cells.birth(pc, rd, c[i].type);
      if (b < threshold) {
        out.emplace_back(b, cell.index + step[i]);
        if (row_down[off] & static_cast<uint8_t>(bit << rd_down_shift))
          has_apparent = true;
      }
    }
  };
  // True when the row is in an apparent pair with a facet.
  auto apparent = [&, row_down, rd_down_shift, origin](const Cube &row) {
    const Cube at = plain(row);
    return ((row_down[g.cell_ptr(at.x(), at.y(), at.z(), at.w()) - origin] >>
             (at.m() + rd_down_shift)) &
            1u) != 0u;
  };
  // That facet: the column that owns the row.  Precondition: apparent(row) is
  // true, so the maximum facet birth equals row.birth and the first facet
  // matching it is the youngest facet.  Returns the facet's own birth fb (not
  // row.birth) to preserve signed-zero bits.
  auto owner_of = [&](const Cube &row) {
    const Cube at = plain(row);
    const uint8_t m = at.m();
    const uint8_t last = last_of(at);
    const double *p = g.cell_ptr(at.x(), at.y(), at.z(), at.w());
    const CellTables &around = tables[last];
    const Neighbor *f = around.facet[rd][m];
    const int count = around.facet_count[rd][m];
    for (int i = 0; i < count; ++i) {
      const double fb = cells.birth(p + f[i].delta, dim, f[i].type);
      if (fb == row.birth)
        return Cube(fb, row.index + around.facet_step[rd][m][i]);
    }
    return Cube();
  };

  const unsigned workers =
      cubicalripser::worker_count(config.num_threads, ctl_size, 1024);
  const unsigned row_workers =
      cubicalripser::worker_count(config.num_threads, rows.size(), size_t{1} << 14);

  owner_size = rows.size();
  owner.reset(new std::atomic<uint32_t>[owner_size]);
  {
    std::atomic<uint32_t> *const o = owner.get();
    cubicalripser::parallel_blocks(owner_size, row_workers,
                                   [o](unsigned, size_t begin, size_t end) {
                                     for (size_t r = begin; r < end; ++r)
                                       o[r].store(kNoCell, std::memory_order_relaxed);
                                   });
  }
  if (config.verbose) {
    std::cout << "# columns to reduce: " << ctl_size << std::endl;
  }
  if (ctl_size == 0) {
    up[rd].release();
    down[rd].release();
    return;
  }

  std::atomic<uint32_t> *const owners = owner.get();
  {
    // The numbers of the rows that can be pivots.
    RankMap rank(rows, row_workers, [&, row_up](const Cube &c) {
      return ((row_up[position(c)] >> plain(c).m()) & 1u) == 0u;
    });
    lap("rows");

    typedef typename Field::Entry Entry;
  typedef typename LazyColumn<Field>::Stored Stored;
  // A column at work on one thread: the rows over the critical cells in
  // `work`, and in `lazy` the rows that were not looked at yet.
  struct Reducer {
    WorkRows<Field, Coef> work;
    LazyColumn<Field> lazy;
    bool lazy_active = false; // `lazy` may hold rows
    bool lazy_used = false;   // `lazy` has to be cleared
    WordArena arena;
    std::deque<Stored> tails;
    CachedColumn batch;
    Stored runs, runs_tmp;
    std::vector<size_t> run_ends, run_ends_tmp;
    std::vector<uint32_t> scratch, scratch_coefs;
    uint64_t replaced = 0, cells = 0, cut = 0, direct = 0, additions = 0, taken = 0;
  };
  std::vector<Reducer> reducers(workers);
  // The stored form of each column: the number of its rows (with kTailFlag
  // when rows follow that were not looked at), then the rows from the pivot
  // on, over F_p then their coefficients (see coef_words), then for kTailFlag
  // the address of those other rows in pivot order, with their coefficients.  The first row
  // of a stored column comes before all the rows it stands for.
  std::unique_ptr<std::atomic<const uint32_t *>[]> stored(
      new std::atomic<const uint32_t *>[ctl_size]);
  static const uint32_t kZeroColumn[1] = {0};

  // Each column with its rows in apparent pairs replaced by the rest of
  // their owners' columns, in pivot order.  Past `budget` such rows, and once
  // the column has a critical row to start with, the rest is left as it is.
  const uint32_t budget = expansion_budget();
  std::atomic<size_t> next{0};
  constexpr size_t kChunk = 256;
  cubicalripser::parallel_blocks(
      workers, workers, [&](unsigned worker, size_t, size_t) {
        Reducer &w = reducers[worker];
        Field field;
        field.set_up(g, dim, 0);
        typename Field::Heap heap;
        CachedColumn batch;
        std::vector<uint64_t> keys; // the critical rows of a chunk's columns
        std::vector<uint32_t> key_coefs; // over F_p, their coefficients
        std::vector<uint32_t> found;
        struct Pending {
          size_t end;
          const Stored *tail;
        };
        std::vector<Pending> pending;
        uint64_t replaced = 0, cells_out = 0, cut = 0;
        // The next row with the sum of its coefficients; false when it is 0.
        auto pop = [&heap, &field](Entry &row) {
          row = heap.top();
          heap.pop();
          typename Field::Sum sum = field.accumulate(typename Field::Sum(0), row);
          while (!heap.empty() && Field::cube(heap.top()).index == Field::cube(row).index) {
            sum = field.accumulate(sum, heap.top());
            heap.pop();
          }
          row = field.entry(Field::cube(row), sum);
          return field.nonzero(sum);
        };
        for (;;) {
          cubicalripser::check_interrupt(config.interrupt);
          const size_t begin = next.fetch_add(kChunk);
          if (begin >= ctl_size)
            break;
          const size_t end = std::min(ctl_size, begin + kChunk);
          keys.clear();
          key_coefs.clear();
          pending.clear();
          for (size_t i = begin; i < end; ++i) {
            bool has_apparent = false;
            coboundary(ctr[i], batch, has_apparent);
            if (!has_apparent) {
              // coboundary emits distinct cofaces in decreasing index order.
              // A stable insertion sort by increasing birth matches heap pop
              // order (smallest birth first, largest index on ties, ±0 equal).
              field.reset();
              for (size_t a = 1; a < batch.size(); ++a) {
                const Cube cur = batch[a];
                size_t b = a;
                while (b > 0 && cur.birth < batch[b - 1].birth) {
                  batch[b] = batch[b - 1];
                  --b;
                }
                batch[b] = cur;
              }
              for (const Cube &c : batch) {
                keys.push_back(c.index);
                if constexpr (Field::has_coefficients)
                  key_coefs.push_back(Field::coef(field.term(ctr[i], c)));
              }
              pending.push_back({keys.size(), nullptr});
              continue;
            }
            heap.clear();
            field.reset();
            for (const Cube &c : batch)
              heap.push(field.term(ctr[i], c));
            const size_t first = keys.size();
            const Stored *tail = nullptr;
            uint32_t passed = 0;
            Entry lead;
            while (!heap.empty()) {
              if (!pop(lead))
                continue;
              const Cube &cell = Field::cube(lead);
              if (!apparent(cell)) {
                keys.push_back(cell.index);
                if constexpr (Field::has_coefficients)
                  key_coefs.push_back(Field::coef(lead));
                continue;
              }
              if (passed >= budget && keys.size() != first) {
                Stored rest(1, lead);
                Entry row;
                while (!heap.empty()) {
                  if (pop(row))
                    rest.push_back(row);
                }
                w.tails.push_back(std::move(rest));
                tail = &w.tails.back();
                ++cut;
                break;
              }
              ++passed;
              const Cube face = owner_of(cell);
              bool ignored = false;
              coboundary(face, batch, ignored);
              field.cancel_by_face(lead, face);
              for (const Cube &c : batch) {
                if (c.index != cell.index)
                  heap.push(field.term(face, c));
              }
            }
            replaced += passed;
            pending.push_back({keys.size(), tail});
          }
          // The rows' numbers, with the memory they are read from asked for
          // ahead.
          found.resize(keys.size());
          for (const uint64_t key : keys)
            rank.prefetch_slot(key);
          for (const uint64_t key : keys)
            rank.prefetch_cell(key);
          for (size_t k = 0; k < keys.size(); ++k)
            found[k] = rank.find(keys[k]);
          size_t at = 0;
          for (size_t i = begin; i < end; ++i) {
            const Pending &pd = pending[i - begin];
            const uint32_t count = static_cast<uint32_t>(pd.end - at);
            const uint32_t *block = kZeroColumn;
            if (count != 0) {
              const size_t words = size_t{count} + coef_words<Field, Coef>(count);
              uint32_t *b =
                  w.arena.allocate(1 + words + (pd.tail != nullptr ? kTailWords : 0));
              b[0] = count | (pd.tail != nullptr ? kTailFlag : 0u);
              std::copy(found.begin() + at, found.begin() + pd.end, b + 1);
              if constexpr (Field::has_coefficients)
                store_coefs<Coef>(b + 1 + count, key_coefs, at, pd.end);
              if (pd.tail != nullptr)
                std::memcpy(b + 1 + words, &pd.tail, sizeof(pd.tail));
              block = b;
            }
            stored[i].store(block, std::memory_order_relaxed);
            at = pd.end;
          }
          cells_out += keys.size();
        }
        w.replaced = replaced;
        w.cells = cells_out;
        w.cut = cut;
      },
      config.interrupt);
  lap("expand");
  {
    uint64_t total_cut = 0;
    for (const Reducer &w : reducers)
      total_cut += w.cut;
    if (total_cut == 0) {
      rank.release();
      up[rd].release();
      down[rd].release();
    }
  }

  next.store(0);
  constexpr size_t kReduceChunk = 128;
  cubicalripser::parallel_blocks(
      workers, workers, [&](unsigned worker, size_t, size_t) {
        Reducer &w = reducers[worker];
        {
          Field field;
          field.set_up(g, dim, 0);
          w.work.set_up(rows.size(), field);
        }
        w.lazy.set_up(g, dim, 0);
        const CubeComparator earlier_column; // the later of two rows as pivots
        uint64_t direct = 0, additions = 0, taken = 0;

        // Adds a stored column times the factor.
        const uint32_t modulus = config.modulus;
        auto add = [&w, modulus](const uint32_t *block, uint32_t factor) {
          const uint32_t count = block_size(block);
          if constexpr (Field::has_coefficients) {
            const uint32_t *coefs = block + 1 + count;
            if (factor == 1u) {
              for (uint32_t k = 1; k <= count; ++k)
                w.work.add(block[k], load_coef<Coef>(coefs, k - 1));
            } else if (factor == modulus - 1u) {
              for (uint32_t k = 1; k <= count; ++k) {
                const uint32_t c = load_coef<Coef>(coefs, k - 1);
                w.work.add(block[k], c == 0u ? 0u : modulus - c);
              }
            } else {
              const PrimeMultiplier mul_by(factor, modulus);
              for (uint32_t k = 1; k <= count; ++k)
                w.work.add(block[k], mul_by(load_coef<Coef>(coefs, k - 1)));
            }
          } else {
            for (uint32_t k = 1; k <= count; ++k)
              w.work.toggle(block[k]);
          }
          if (const Stored *tail = block_tail<Field, Coef>(block)) {
            w.lazy.set_factor(factor);
            w.lazy.add_run(tail->data(), tail->data() + tail->size());
            w.lazy_active = w.lazy_used = true;
          }
        };
        // The factor by which a stored column whose pivot is that of the
        // column at work cancels it.
        auto cancelling = [&w](const uint32_t *block) {
          return w.work.cancel_factor(block[1], pivot_coef<Field, Coef>(block));
        };
        // The pivot of the column at work, kNoCell when the column is zero.
        auto lead = [&]() -> uint32_t {
          for (;;) {
            const uint32_t r = w.work.max();
            if (!w.lazy_active)
              return r;
            const Cube h = w.lazy.pop_pivot();
            if (h.index == NONE) {
              w.lazy_active = false;
              return r;
            }
            if (apparent(h)) {
              if (r != kNoCell && earlier_column(h, rows[r])) {
                w.lazy.unpop();
                return r;
              }
              const Cube face = owner_of(h);
              bool ignored = false;
              coboundary(face, w.batch, ignored);
              w.lazy.cancel_held_by(face);
              w.lazy.add_fresh(face, w.batch); // h cancels
              continue;
            }
            const uint32_t rh = rank.find(h.index);
            if (r != kNoCell && rh < r) {
              w.lazy.unpop();
              return r;
            }
            if constexpr (Field::has_coefficients) {
              const uint32_t c = w.lazy.held_coef();
              w.lazy.drop();
              w.work.add(rh, c);
            } else {
              w.lazy.drop();
              w.work.toggle(rh);
            }
          }
        };
        // Stores the column at work, whose pivot is known, and empties it.
        auto publish = [&]() -> const uint32_t * {
          std::vector<uint32_t> &ranks = w.scratch;
          std::vector<uint32_t> &coefs = w.scratch_coefs;
          ranks.clear();
          if constexpr (Field::has_coefficients)
            coefs.clear();
          w.work.drain(ranks, coefs);
          const Stored *tail = nullptr;
          if (w.lazy_used) {
            if (w.lazy_active) {
              Stored rest =
                  w.lazy.reduced(w.runs, w.runs_tmp, w.run_ends, w.run_ends_tmp);
              if (!rest.empty()) {
                w.tails.push_back(std::move(rest));
                tail = &w.tails.back();
              }
            }
            w.lazy.clear();
            w.lazy_active = w.lazy_used = false;
          }
          const uint32_t count = static_cast<uint32_t>(ranks.size());
          const size_t words = size_t{count} + coef_words<Field, Coef>(count);
          uint32_t *block = w.arena.allocate(1 + words + (tail != nullptr ? kTailWords : 0));
          block[0] = count | (tail != nullptr ? kTailFlag : 0u);
          std::copy(ranks.begin(), ranks.end(), block + 1);
          if constexpr (Field::has_coefficients)
            store_coefs<Coef>(block + 1 + count, coefs, 0, count);
          if (tail != nullptr)
            std::memcpy(block + 1 + words, &tail, sizeof(tail));
          return block;
        };

        for (;;) {
          const size_t begin = next.fetch_add(kReduceChunk);
          if (begin >= ctl_size)
            break;
          const size_t end = std::min(ctl_size, begin + kReduceChunk);
          for (size_t i = begin; i < end; ++i) {
            cubicalripser::check_interrupt(config.interrupt);
            // The column at work is `cur`: as stored in `block`, or in `w`
            // when loaded.  No other thread works on it.
            uint32_t cur = static_cast<uint32_t>(i);
            const uint32_t *block = stored[cur].load();
            bool loaded = false, added = false;
            for (;;) {
              uint32_t p;
              if (!loaded) {
                if (block_size(block) == 0)
                  break;
                p = block[1];
              } else {
                p = lead();
                if (p == kNoCell) {
                  if (w.lazy_used) {
                    w.lazy.clear();
                    w.lazy_used = false;
                  }
                  w.work.forget();
                  stored[cur].store(kZeroColumn);
                  break;
                }
              }
              uint32_t j = owners[p].load();
              if (j == kNoCell || j > cur) {
                // The pivot is free, or held by a later column, from which
                // it is taken: the reduction of that column goes on here.
                if (loaded) {
                  block = publish();
                  stored[cur].store(block);
                  loaded = false;
                }
                if (!owners[p].compare_exchange_strong(j, cur))
                  continue;
                if (j == kNoCell) {
                  direct += added ? 0 : 1;
                  break;
                }
                add(stored[j].load(), 1u);
                add(block, cancelling(block));
                loaded = added = true;
                cur = j;
                ++taken;
                ++additions;
                continue;
              }
              // An earlier column holds the pivot.
              const uint32_t *other = stored[j].load();
              if (block_size(other) == 0 || other[1] != p)
                continue; // that column moved on
              if (!loaded) {
                add(block, 1u);
                loaded = true;
              }
              add(other, cancelling(other));
              added = true;
              ++additions;
            }
          }
        }
        w.direct = direct;
        w.additions = additions;
        w.taken = taken;
      },
      config.interrupt);
  if (config.verbose) {
    uint64_t replaced = 0, cells_out = 0, cut = 0, direct = 0, additions = 0, taken = 0;
    for (const Reducer &w : reducers) {
      replaced += w.replaced;
      cells_out += w.cells;
      cut += w.cut;
      direct += w.direct;
      additions += w.additions;
      taken += w.taken;
    }
    std::cout << "# rows in apparent pairs replaced: " << replaced << std::endl;
    std::cout << "# critical rows in the columns: " << cells_out << " (" << cut
              << " columns cut short)" << std::endl;
    std::cout << "# pairs without additions: " << direct << std::endl;
    std::cout << "# additions: " << additions << " (" << taken
              << " after taking a pivot from a later column)" << std::endl;
  }
  lap("reduce");
  }
  up[rd].release();
  down[rd].release();

  // The pairs, in the order of the columns.
  std::vector<uint32_t> low(ctl_size, kNoCell);
  {
    uint32_t *const l = low.data();
    cubicalripser::parallel_blocks(owner_size, row_workers,
                                   [l, owners](unsigned, size_t begin, size_t end) {
                                     for (size_t r = begin; r < end; ++r) {
                                       const uint32_t j = owners[r].load(std::memory_order_relaxed);
                                       if (j != kNoCell)
                                         l[j] = static_cast<uint32_t>(r);
                                     }
                                   });
  }
  if (dim == maxdim)
    owner.reset();
  if (ctl_size >= kTwoPassMinCols) {
    const size_t n_words = (ctl_size + 63) / 64;
    std::vector<uint64_t> emit_bits(n_words, 0);
    std::vector<size_t> counts(workers, 0);
    std::vector<size_t> owned_counts(workers, 0);
    cubicalripser::parallel_blocks(
        n_words, workers,
        [&](unsigned worker, size_t w_begin, size_t w_end) {
          size_t cnt = 0, owned = 0;
          for (size_t w_idx = w_begin; w_idx < w_end; ++w_idx) {
            if ((w_idx & 0xfffu) == 0u)
              cubicalripser::check_interrupt(config.interrupt);
            const size_t base_i = w_idx << 6;
            const size_t lim = std::min<size_t>(64, ctl_size - base_i);
            uint64_t mask = 0;
            for (size_t b = 0; b < lim; ++b) {
              const size_t i = base_i + b;
              const uint32_t r = low[i];
              owned += (r != kNoCell);
              const bool keep =
                  (r == kNoCell) ? (ctr[i].birth != threshold) : (ctr[i].birth != rows[r].birth);
              if (keep)
                mask |= uint64_t{1} << b;
            }
            emit_bits[w_idx] = mask;
            if (mask != 0) {
              for (uint64_t tmp = mask; tmp != 0; tmp &= tmp - 1)
                ++cnt;
            }
          }
          counts[worker] = cnt;
          owned_counts[worker] = owned;
        },
        config.interrupt);
    std::vector<size_t> offsets(workers + 1, 0);
    size_t owned_next = 0;
    for (unsigned w = 0; w < workers; ++w) {
      offsets[w + 1] = offsets[w] + counts[w];
      owned_next += owned_counts[w];
    }
    const bool is_final = (dim == maxdim);
    const size_t base_idx = reserve_and_extend_output(
        offsets[workers], is_final, is_final ? size_t{0} : max_future_pairs(dim, owned_next));
    if (offsets[workers] != 0) {
      cubicalripser::parallel_blocks(
          n_words, workers,
          [&](unsigned worker, size_t w_begin, size_t w_end) {
            size_t cursor = base_idx + offsets[worker];
            for (size_t w_idx = w_begin; w_idx < w_end; ++w_idx) {
              if ((w_idx & 0xfffu) == 0u)
                cubicalripser::check_interrupt(config.interrupt);
              uint64_t mask = emit_bits[w_idx];
              const size_t base_i = w_idx << 6;
              while (mask != 0) {
                const unsigned b = lowest_bit(mask);
                mask &= mask - 1;
                const size_t i = base_i + b;
                const Cube &s = ctr[i];
                const uint32_t r = low[i];
                if (r == kNoCell) {
                  write_pair_at(cursor++, dim, s, nullptr);
                } else {
                  write_pair_at(cursor++, dim, s, &rows[r]);
                }
              }
            }
          },
          config.interrupt);
    }
    std::vector<uint32_t>().swap(low);
    std::vector<Cube>().swap(columns);
    if (dim == maxdim)
      std::vector<Cube>().swap(critical[rd]);
  } else {
    std::vector<Found> found(workers);
    cubicalripser::parallel_blocks(
        ctl_size, workers, [&](unsigned worker, size_t begin, size_t end) {
          Found &out = found[worker];
          for (size_t i = begin; i < end; ++i) {
            const Cube &s = ctr[i];
            if (low[i] == kNoCell) {
              if (s.birth != threshold)
                add(out, dim, s, nullptr);
            } else if (s.birth != rows[low[i]].birth) {
              add(out, dim, s, &rows[low[i]]);
            }
          }
        });
    std::vector<uint32_t>().swap(low);
    std::vector<Cube>().swap(columns);
    if (dim == maxdim)
      std::vector<Cube>().swap(critical[rd]);
    append(found, dim == maxdim ? 0 : -1);
  }
  lap("pairs");
}

void CriticalPairs::Impl::emit_pairs_from_low(uint8_t dim, const std::vector<Cube> &ctr,
                                              const std::vector<Cube> &rows,
                                              const std::vector<uint32_t> &low) {
  const size_t ctl_size = ctr.size();
  const double threshold = g.threshold;
  const unsigned workers =
      cubicalripser::worker_count(config.num_threads, ctl_size, 1024);
  if (ctl_size >= kTwoPassMinCols) {
    const size_t n_words = (ctl_size + 63) / 64;
    std::vector<uint64_t> emit_bits(n_words, 0);
    std::vector<size_t> counts(workers, 0);
    std::vector<size_t> owned_counts(workers, 0);
    cubicalripser::parallel_blocks(
        n_words, workers,
        [&](unsigned worker, size_t w_begin, size_t w_end) {
          size_t cnt = 0, owned = 0;
          for (size_t w_idx = w_begin; w_idx < w_end; ++w_idx) {
            if ((w_idx & 0xfffu) == 0u)
              cubicalripser::check_interrupt(config.interrupt);
            const size_t base_i = w_idx << 6;
            const size_t lim = std::min<size_t>(64, ctl_size - base_i);
            uint64_t mask = 0;
            for (size_t b = 0; b < lim; ++b) {
              const size_t i = base_i + b;
              const uint32_t r = low[i];
              if (r == kClearedByH1)
                continue;
              owned += (r != kNoCell);
              const bool keep =
                  (r == kNoCell) ? (ctr[i].birth != threshold) : (ctr[i].birth != rows[r].birth);
              if (keep)
                mask |= uint64_t{1} << b;
            }
            emit_bits[w_idx] = mask;
            if (mask != 0) {
              for (uint64_t tmp = mask; tmp != 0; tmp &= tmp - 1)
                ++cnt;
            }
          }
          counts[worker] = cnt;
          owned_counts[worker] = owned;
        },
        config.interrupt);
    std::vector<size_t> offsets(workers + 1, 0);
    size_t owned_next = 0;
    for (unsigned w = 0; w < workers; ++w) {
      offsets[w + 1] = offsets[w] + counts[w];
      owned_next += owned_counts[w];
    }
    const bool is_final = (dim == maxdim);
    const size_t base_idx = reserve_and_extend_output(
        offsets[workers], is_final, is_final ? size_t{0} : max_future_pairs(dim, owned_next));
    if (offsets[workers] != 0) {
      cubicalripser::parallel_blocks(
          n_words, workers,
          [&](unsigned worker, size_t w_begin, size_t w_end) {
            size_t cursor = base_idx + offsets[worker];
            for (size_t w_idx = w_begin; w_idx < w_end; ++w_idx) {
              if ((w_idx & 0xfffu) == 0u)
                cubicalripser::check_interrupt(config.interrupt);
              uint64_t mask = emit_bits[w_idx];
              const size_t base_i = w_idx << 6;
              while (mask != 0) {
                const unsigned b = lowest_bit(mask);
                mask &= mask - 1;
                const size_t i = base_i + b;
                const Cube &s = ctr[i];
                const uint32_t r = low[i];
                if (r == kNoCell) {
                  write_pair_at(cursor++, dim, s, nullptr);
                } else {
                  write_pair_at(cursor++, dim, s, &rows[r]);
                }
              }
            }
          },
          config.interrupt);
    }
  } else {
    std::vector<Found> found(workers);
    cubicalripser::parallel_blocks(
        ctl_size, workers, [&](unsigned worker, size_t begin, size_t end) {
          Found &out = found[worker];
          for (size_t i = begin; i < end; ++i) {
            const uint32_t r = low[i];
            if (r == kClearedByH1)
              continue;
            const Cube &s = ctr[i];
            if (r == kNoCell) {
              if (s.birth != threshold)
                add(out, dim, s, nullptr);
            } else if (s.birth != rows[r].birth) {
              add(out, dim, s, &rows[r]);
            }
          }
        });
    append(found, dim == maxdim ? 0 : -1);
  }
}

void CriticalPairs::Impl::emit_stashed_h2() {
  Lap lap(config.verbose);
  h2_ready = false;
  if (creators_dim2 != nullptr) {
    creators_dim2->clear();
    const std::vector<Cube> &squares = critical[2];
    size_t kept = 0;
    for (size_t s = 0; s < squares.size(); ++s) {
      if ((s & 0x3ffffu) == 0u)
        cubicalripser::check_interrupt(config.interrupt);
      kept += (h2_low[s] != kClearedByH1);
    }
    creators_dim2->reserve(kept);
    for (size_t s = 0; s < squares.size(); ++s) {
      if ((s & 0x3ffffu) == 0u)
        cubicalripser::check_interrupt(config.interrupt);
      if (h2_low[s] != kClearedByH1)
        creators_dim2->push_back(plain(squares[s]));
    }
  }
  if (maxdim == 2)
    owner.reset();
  emit_pairs_from_low(2, critical[2], critical[3], h2_low);
  std::vector<uint32_t>().swap(h2_low);
  std::vector<Cube>().swap(critical[2]);
  if (maxdim == 2)
    std::vector<Cube>().swap(critical[3]);
  lap("pairs");
}

// Joint 4D H_1 + H_2 reduction of critical squares in opposite filtration
// directions with cross-clearing and first-incidence certificates:
//   - B = J_E (D^1)^T J_S reduces critical squares oldest -> youngest against
//     surviving critical edges (pivot = youngest edge).
//   - D^2 reduces critical squares youngest -> oldest against eligible
//     critical 3-facets (pivot = oldest 3-facet).
// Because D^2 * D^1 = 0, any square whose column is nonzero in one reduction
// lies in the span of earlier columns of the opposite reduction and clears
// there.  Splitting near the cheap prefixes of both directions avoids the
// dense tail fill-in of full single-direction 4D H_1 cohomology reduction.
template <bool T, typename Field, typename Coef>
void CriticalPairs::Impl::reduce_4d_split() {
  const size_t E = columns.size();
  const size_t S = critical[2].size();
  const size_t F = critical[3].size();
  if (E == 0 || S == 0 || F == 0) {
    reduce<T, Field, Coef>(1);
    return;
  }
  if (E >= kNoCell || S >= kTailFlag || F >= kTailFlag) {
    throw std::length_error("too many cells to reduce (at most 2^31 - 1 per dimension)");
  }

  const Cells<T> cells(g, tables.data());
  Lap lap(config.verbose);
  const double threshold = g.threshold;
  const double *const origin = base;

  static const uint32_t kZeroColumn[1] = {0};
  typedef typename Field::Entry Entry;
  typedef typename LazyColumn<Field>::Stored Stored;

  struct SplitReducer {
    WorkRows<Field, Coef> work;
    LazyColumn<Field> lazy;
    bool lazy_active = false;
    bool lazy_used = false;
    WordArena arena;
    std::deque<Stored> tails;
    CachedColumn batch;
    Stored runs, runs_tmp;
    std::vector<size_t> run_ends, run_ends_tmp;
    std::vector<uint32_t> scratch, scratch_coefs;
    uint64_t replaced = 0, cells_cnt = 0, cut = 0, direct = 0, additions = 0, taken = 0;
  };

  // --- Phase 1: Expand D^1 (surviving critical edges -> critical squares) ---
  const std::vector<Cube> &edges = columns;
  const std::vector<Cube> &squares = critical[2];
  const unsigned e_workers = cubicalripser::worker_count(config.num_threads, E, 1024);
  const unsigned s_workers = cubicalripser::worker_count(config.num_threads, S, 1024);
  const unsigned s_row_workers =
      cubicalripser::worker_count(config.num_threads, S, size_t{1} << 14);
  const uint32_t modulus = config.modulus;

  // Shared lock-free reduction engine over [col_begin, col_end).  When UseLazy
  // is std::false_type, all lazy-tail branches are eliminated at compile time.
  auto run_matrix_reduce = [&](auto use_lazy_tag, size_t col_begin, size_t col_end,
                               unsigned workers, std::atomic<uint32_t> *owners_arr,
                               std::atomic<const uint32_t *> *stored_arr,
                               std::vector<SplitReducer> &reds, auto &&skip_col,
                               auto &&resolve_lazy_lead) {
    if (col_begin >= col_end)
      return;
    using UseLazy = decltype(use_lazy_tag);
    constexpr size_t kReduceChunk = 128;
    std::atomic<size_t> next{col_begin};
    cubicalripser::parallel_blocks(
        workers, workers,
        [&, col_end, owners_arr, stored_arr, modulus](unsigned worker, size_t, size_t) {
          SplitReducer &w = reds[worker];
          uint64_t direct = 0, additions = 0, taken = 0;
          auto add = [&w, modulus](const uint32_t *block, uint32_t factor) {
            const uint32_t count = block_size(block);
            if constexpr (Field::has_coefficients) {
              const uint32_t *coefs = block + 1 + count;
              if (factor == 1u) {
                for (uint32_t k = 1; k <= count; ++k)
                  w.work.add(block[k], load_coef<Coef>(coefs, k - 1));
              } else if (factor == modulus - 1u) {
                for (uint32_t k = 1; k <= count; ++k) {
                  const uint32_t c = load_coef<Coef>(coefs, k - 1);
                  w.work.add(block[k], c == 0u ? 0u : modulus - c);
                }
              } else {
                const PrimeMultiplier mul_by(factor, modulus);
                for (uint32_t k = 1; k <= count; ++k)
                  w.work.add(block[k], mul_by(load_coef<Coef>(coefs, k - 1)));
              }
            } else {
              for (uint32_t k = 1; k <= count; ++k)
                w.work.toggle(block[k]);
            }
            if constexpr (UseLazy::value) {
              if (const Stored *tail = block_tail<Field, Coef>(block)) {
                w.lazy.set_factor(factor);
                w.lazy.add_run(tail->data(), tail->data() + tail->size());
                w.lazy_active = w.lazy_used = true;
              }
            }
          };
          auto cancelling = [&w](const uint32_t *block) {
            return w.work.cancel_factor(block[1], pivot_coef<Field, Coef>(block));
          };
          auto publish = [&w]() -> const uint32_t * {
            std::vector<uint32_t> &ranks = w.scratch;
            std::vector<uint32_t> &coefs = w.scratch_coefs;
            ranks.clear();
            if constexpr (Field::has_coefficients)
              coefs.clear();
            w.work.drain(ranks, coefs);
            const Stored *tail = nullptr;
            if constexpr (UseLazy::value) {
              if (w.lazy_used) {
                if (w.lazy_active) {
                  Stored rest =
                      w.lazy.reduced(w.runs, w.runs_tmp, w.run_ends, w.run_ends_tmp);
                  if (!rest.empty()) {
                    w.tails.push_back(std::move(rest));
                    tail = &w.tails.back();
                  }
                }
                w.lazy.clear();
                w.lazy_active = w.lazy_used = false;
              }
            }
            const uint32_t count = static_cast<uint32_t>(ranks.size());
            const size_t words = size_t{count} + coef_words<Field, Coef>(count);
            uint32_t *block = w.arena.allocate(1 + words + (tail != nullptr ? kTailWords : 0));
            block[0] = count | (tail != nullptr ? kTailFlag : 0u);
            std::copy(ranks.begin(), ranks.end(), block + 1);
            if constexpr (Field::has_coefficients)
              store_coefs<Coef>(block + 1 + count, coefs, 0, count);
            if constexpr (UseLazy::value) {
              if (tail != nullptr)
                std::memcpy(block + 1 + words, &tail, sizeof(tail));
            }
            return block;
          };

          for (;;) {
            const size_t begin = next.fetch_add(kReduceChunk);
            if (begin >= col_end)
              break;
            const size_t end = std::min(col_end, begin + kReduceChunk);
            for (size_t i = begin; i < end; ++i) {
              cubicalripser::check_interrupt(config.interrupt);
              if (skip_col(i))
                continue;
              uint32_t cur = static_cast<uint32_t>(i);
              const uint32_t *block = stored_arr[cur].load();
              bool loaded = false, added = false;
              for (;;) {
                uint32_t p;
                if (!loaded) {
                  if (block_size(block) == 0)
                    break;
                  p = block[1];
                } else {
                  if constexpr (UseLazy::value)
                    p = resolve_lazy_lead(w);
                  else
                    p = w.work.max();
                  if (p == kNoCell) {
                    if constexpr (UseLazy::value) {
                      if (w.lazy_used) {
                        w.lazy.clear();
                        w.lazy_used = false;
                      }
                    }
                    w.work.forget();
                    stored_arr[cur].store(kZeroColumn);
                    break;
                  }
                }
                uint32_t j = owners_arr[p].load();
                if (j == kNoCell || j > cur) {
                  if (loaded) {
                    block = publish();
                    stored_arr[cur].store(block);
                    loaded = false;
                  }
                  if (!owners_arr[p].compare_exchange_strong(j, cur))
                    continue;
                  if (j == kNoCell) {
                    direct += added ? 0 : 1;
                    break;
                  }
                  add(stored_arr[j].load(), 1u);
                  add(block, cancelling(block));
                  loaded = added = true;
                  cur = j;
                  ++taken;
                  ++additions;
                  continue;
                }
                const uint32_t *other = stored_arr[j].load();
                if (block_size(other) == 0 || other[1] != p)
                  continue;
                if (!loaded) {
                  add(block, 1u);
                  loaded = true;
                }
                add(other, cancelling(other));
                added = true;
                ++additions;
              }
            }
          }
          w.direct += direct;
          w.additions += additions;
          w.taken += taken;
        },
        config.interrupt);
  };

  std::vector<SplitReducer> reducers_M(e_workers);
  std::unique_ptr<std::atomic<const uint32_t *>[]> stored_M(
      new std::atomic<const uint32_t *>[E]);
  {
    const uint8_t *const sq_up = up[2].data();
    const uint8_t *const sq_down = down[2].data();
    auto coboundary_1 = [&, sq_up, sq_down, origin](const Cube &cell, CachedColumn &out,
                                                    bool &has_apparent) {
      out.clear();
      has_apparent = false;
      const Cube at = plain(cell);
      const uint8_t m = at.m();
      const double *p = g.cell_ptr(at.x(), at.y(), at.z(), at.w());
      const CellTables &around = tables[first_of(at)];
      const Neighbor *c = around.coface[1][m];
      const uint64_t *step = around.coface_step[1][m];
      const int count = around.coface_count[1][m];
      for (int idx = 0; idx < count; ++idx) {
        const double *pc = p + c[idx].delta;
        const size_t off = static_cast<size_t>(pc - origin);
        const uint8_t bit = static_cast<uint8_t>(1u << c[idx].type);
        if (sq_up[off] & bit)
          continue;
        const double b = cells.birth(pc, 2, c[idx].type);
        if (b < threshold) {
          out.emplace_back(b, cell.index + step[idx]);
          if (sq_down[off] & bit)
            has_apparent = true;
        }
      }
    };
    auto apparent_2 = [&, sq_down, origin](const Cube &row) {
      const Cube at = plain(row);
      return ((sq_down[g.cell_ptr(at.x(), at.y(), at.z(), at.w()) - origin] >> at.m()) & 1u) !=
             0u;
    };
    auto owner_of_2 = [&](const Cube &row) {
      const Cube at = plain(row);
      const uint8_t m = at.m();
      const uint8_t last = last_of(at);
      const double *p = g.cell_ptr(at.x(), at.y(), at.z(), at.w());
      const CellTables &around = tables[last];
      const Neighbor *f = around.facet[2][m];
      const int count = around.facet_count[2][m];
      for (int idx = 0; idx < count; ++idx) {
        const double fb = cells.birth(p + f[idx].delta, 1, f[idx].type);
        if (fb == row.birth)
          return Cube(fb, row.index + around.facet_step[2][m][idx]);
      }
      return Cube();
    };

    RankMap rank2(squares, s_row_workers, [&, sq_up](const Cube &c) {
      return ((sq_up[position(c)] >> plain(c).m()) & 1u) == 0u;
    });
    lap("H1 rows");

    const uint32_t budget = expansion_budget();
    std::atomic<size_t> next{0};
    constexpr size_t kChunk = 256;
    cubicalripser::parallel_blocks(
        e_workers, e_workers,
        [&](unsigned worker, size_t, size_t) {
          SplitReducer &w = reducers_M[worker];
          Field field;
          field.set_up(g, 1, 0);
          typename Field::Heap heap;
          CachedColumn batch;
          std::vector<uint64_t> keys;
          std::vector<uint32_t> key_coefs;
          std::vector<uint32_t> found;
          struct Pending {
            size_t end;
            const Stored *tail;
          };
          std::vector<Pending> pending;
          uint64_t replaced = 0, cells_cnt = 0, cut = 0;
          auto pop = [&heap, &field](Entry &row) {
            row = heap.top();
            heap.pop();
            typename Field::Sum sum = field.accumulate(typename Field::Sum(0), row);
            while (!heap.empty() && Field::cube(heap.top()).index == Field::cube(row).index) {
              sum = field.accumulate(sum, heap.top());
              heap.pop();
            }
            row = field.entry(Field::cube(row), sum);
            return field.nonzero(sum);
          };
          for (;;) {
            cubicalripser::check_interrupt(config.interrupt);
            const size_t begin = next.fetch_add(kChunk);
            if (begin >= E)
              break;
            const size_t end = std::min(E, begin + kChunk);
            keys.clear();
            key_coefs.clear();
            pending.clear();
            for (size_t i = begin; i < end; ++i) {
              bool has_apparent = false;
              coboundary_1(edges[i], batch, has_apparent);
              if (!has_apparent) {
                field.reset();
                for (size_t a = 1; a < batch.size(); ++a) {
                  const Cube cur = batch[a];
                  size_t b = a;
                  while (b > 0 && cur.birth < batch[b - 1].birth) {
                    batch[b] = batch[b - 1];
                    --b;
                  }
                  batch[b] = cur;
                }
                for (const Cube &c : batch) {
                  keys.push_back(c.index);
                  if constexpr (Field::has_coefficients)
                    key_coefs.push_back(Field::coef(field.term(edges[i], c)));
                }
                pending.push_back({keys.size(), nullptr});
                continue;
              }
              heap.clear();
              field.reset();
              for (const Cube &c : batch)
                heap.push(field.term(edges[i], c));
              const size_t first = keys.size();
              const Stored *tail = nullptr;
              uint32_t passed = 0;
              Entry lead;
              while (!heap.empty()) {
                if (!pop(lead))
                  continue;
                const Cube &cell = Field::cube(lead);
                if (!apparent_2(cell)) {
                  keys.push_back(cell.index);
                  if constexpr (Field::has_coefficients)
                    key_coefs.push_back(Field::coef(lead));
                  continue;
                }
                if (passed >= budget && keys.size() != first) {
                  Stored rest(1, lead);
                  Entry row;
                  while (!heap.empty()) {
                    if (pop(row))
                      rest.push_back(row);
                  }
                  w.tails.push_back(std::move(rest));
                  tail = &w.tails.back();
                  ++cut;
                  break;
                }
                ++passed;
                const Cube face = owner_of_2(cell);
                bool ignored = false;
                coboundary_1(face, batch, ignored);
                field.cancel_by_face(lead, face);
                for (const Cube &c : batch) {
                  if (c.index != cell.index)
                    heap.push(field.term(face, c));
                }
              }
              replaced += passed;
              pending.push_back({keys.size(), tail});
            }
            found.resize(keys.size());
            for (const uint64_t key : keys)
              rank2.prefetch_slot(key);
            for (const uint64_t key : keys)
              rank2.prefetch_cell(key);
            for (size_t k = 0; k < keys.size(); ++k)
              found[k] = rank2.find(keys[k]);
            size_t at = 0;
            for (size_t i = begin; i < end; ++i) {
              const Pending &pd = pending[i - begin];
              const uint32_t count = static_cast<uint32_t>(pd.end - at);
              const uint32_t *block = kZeroColumn;
              if (count != 0) {
                const size_t words = size_t{count} + coef_words<Field, Coef>(count);
                uint32_t *b =
                    w.arena.allocate(1 + words + (pd.tail != nullptr ? kTailWords : 0));
                b[0] = count | (pd.tail != nullptr ? kTailFlag : 0u);
                std::copy(found.begin() + at, found.begin() + pd.end, b + 1);
                if constexpr (Field::has_coefficients)
                  store_coefs<Coef>(b + 1 + count, key_coefs, at, pd.end);
                if (pd.tail != nullptr)
                  std::memcpy(b + 1 + words, &pd.tail, sizeof(pd.tail));
                block = b;
              }
              std::atomic_init(&stored_M[i], block);
              at = pd.end;
            }
            cells_cnt += keys.size();
          }
          w.replaced = replaced;
          w.cells_cnt = cells_cnt;
          w.cut = cut;
        },
        config.interrupt);

    uint64_t total_cut_M = 0;
    for (const SplitReducer &w : reducers_M)
      total_cut_M += w.cut;
    const size_t anchors = static_cast<size_t>(g.ax) * g.ay * g.az * g.aw;
    int split_override = -1;
    if (const char *raw_ov = std::getenv("CRIPSER_4D_SPLIT")) {
      if (raw_ov[0] == '0' || raw_ov[0] == 'f' || raw_ov[0] == 'F')
        split_override = 0;
      else if (raw_ov[0] == '1' || raw_ov[0] == 't' || raw_ov[0] == 'T')
        split_override = 1;
    }
    bool should_split = false;
    if (total_cut_M == 0) {
      if (split_override >= 0) {
        should_split = (split_override == 1);
      } else {
        const uint32_t axes[4] = {g.ax, g.ay, g.az, g.aw};
        bool thin_open_axis = false;
        for (int a = 0; a < 4; ++a) {
          if (((periodic >> a) & 1u) == 0u && axes[a] < 4u)
            thin_open_axis = true;
        }
        const bool sparse_smooth = (anchors >= (size_t{1} << 16) && E * 4 < anchors);
        const bool binary_plateau =
            (S >= 16 && squares[S / 8].birth == squares[(7 * S) / 8].birth);
        const size_t min_edges =
            (periodic != 0) ? (e_workers > 1 ? size_t{12000} : size_t{4096}) : size_t{90000};
        should_split =
            !thin_open_axis && !sparse_smooth && !binary_plateau && (E >= min_edges);
      }
    }
    if (!should_split) {
      // Smooth, thin, small, binary-plateau or cut-tail D^1 inputs: finish
      // reducing the already-expanded D^1 columns in place without
      // re-expanding, leaving dimension(2) to run assemble(2) + reduce(2).
      lap("H1 expand");
      if (total_cut_M == 0) {
        rank2.release();
        up[2].release();
        down[2].release();
      }
      owner_size = S;
      owner.reset(new std::atomic<uint32_t>[S]);
      std::atomic<uint32_t> *const owners_M = owner.get();
      cubicalripser::parallel_blocks(
          S, s_row_workers,
          [this, owners_M](unsigned, size_t begin, size_t end) {
            for (size_t r = begin; r < end; ++r) {
              if ((r & 0x3ffffu) == 0u)
                cubicalripser::check_interrupt(config.interrupt);
              std::atomic_init(&owners_M[r], kNoCell);
            }
          },
          config.interrupt);
      cubicalripser::parallel_blocks(
          e_workers, e_workers, [&](unsigned worker, size_t, size_t) {
            Field field;
            field.set_up(g, 1, 0);
            reducers_M[worker].work.set_up(S, field);
            if (total_cut_M > 0)
              reducers_M[worker].lazy.set_up(g, 1, 0);
          });
      auto lead_M = [&](SplitReducer &w) -> uint32_t {
        const CubeComparator earlier_column;
        for (;;) {
          const uint32_t r = w.work.max();
          if (!w.lazy_active)
            return r;
          const Cube h = w.lazy.pop_pivot();
          if (h.index == NONE) {
            w.lazy_active = false;
            return r;
          }
          if (apparent_2(h)) {
            if (r != kNoCell && earlier_column(h, squares[r])) {
              w.lazy.unpop();
              return r;
            }
            const Cube face = owner_of_2(h);
            bool ignored = false;
            coboundary_1(face, w.batch, ignored);
            w.lazy.cancel_held_by(face);
            w.lazy.add_fresh(face, w.batch);
            continue;
          }
          const uint32_t rh = rank2.find(h.index);
          if (r != kNoCell && rh < r) {
            w.lazy.unpop();
            return r;
          }
          if constexpr (Field::has_coefficients) {
            const uint32_t c = w.lazy.held_coef();
            w.lazy.drop();
            w.work.add(rh, c);
          } else {
            w.lazy.drop();
            w.work.toggle(rh);
          }
        }
      };
      auto no_skip = [](size_t) { return false; };
      if (total_cut_M > 0) {
        run_matrix_reduce(std::true_type{}, 0, E, e_workers, owners_M, stored_M.get(),
                          reducers_M, no_skip, lead_M);
      } else {
        run_matrix_reduce(std::false_type{}, 0, E, e_workers, owners_M, stored_M.get(),
                          reducers_M, no_skip, lead_M);
      }
      stored_M.reset();
      std::vector<SplitReducer>().swap(reducers_M);
      rank2.release();
      up[2].release();
      down[2].release();
      lap("H1 reduce");

      std::vector<uint32_t> low(E, kNoCell);
      {
        uint32_t *const l = low.data();
        cubicalripser::parallel_blocks(
            S, s_row_workers,
            [this, l, owners_M](unsigned, size_t begin, size_t end) {
              for (size_t r = begin; r < end; ++r) {
                if ((r & 0x3ffffu) == 0u)
                  cubicalripser::check_interrupt(config.interrupt);
                const uint32_t j = owners_M[r].load(std::memory_order_relaxed);
                if (j != kNoCell)
                  l[j] = static_cast<uint32_t>(r);
              }
            },
            config.interrupt);
      }
      emit_pairs_from_low(1, columns, squares, low);
      std::vector<uint32_t>().swap(low);
      std::vector<Cube>().swap(columns);
      lap("H1 pairs");
      return;
    }
    rank2.release();
  }
  up[2].release();
  down[2].release();
  lap("H1 expand");

  // --- Phase 2: Certify H_1 destroyers and transpose D^1 -> B ---
  constexpr uint8_t kCertH1 = 1u;
  constexpr uint8_t kCertH2 = 2u;
  constexpr uint8_t kPairedH1 = 4u;
  constexpr uint8_t kPairedH2 = 8u;

  std::unique_ptr<std::atomic<uint8_t>[]> sq_state_buf(new std::atomic<uint8_t>[S]);
  std::atomic<uint8_t> *const sq_state = sq_state_buf.get();
  std::unique_ptr<std::atomic<const uint32_t *>[]> stored_B(
      new std::atomic<const uint32_t *>[S]);
  std::vector<uint32_t> init_B_words;
  {
    std::unique_ptr<std::atomic<uint32_t>[]> deg_buf(new std::atomic<uint32_t>[S]);
    std::atomic<uint32_t> *const deg_B = deg_buf.get();
    cubicalripser::parallel_blocks(
        S, s_row_workers,
        [this, sq_state, deg_B](unsigned, size_t begin, size_t end) {
          for (size_t s = begin; s < end; ++s) {
            if ((s & 0x3ffffu) == 0u)
              cubicalripser::check_interrupt(config.interrupt);
            std::atomic_init(&sq_state[s], uint8_t{0});
            std::atomic_init(&deg_B[s], uint32_t{0});
          }
        },
        config.interrupt);
    const std::atomic<const uint32_t *> *const sm = stored_M.get();
    cubicalripser::parallel_blocks(
        E, e_workers,
        [&, sm, sq_state, deg_B](unsigned, size_t begin, size_t end) {
          for (size_t i = begin; i < end; ++i) {
            if ((i & 0x3fffu) == 0u)
              cubicalripser::check_interrupt(config.interrupt);
            const uint32_t *blk = sm[i].load(std::memory_order_relaxed);
            const uint32_t cnt = block_size(blk);
            if (cnt == 0)
              continue;
            sq_state[blk[1]].fetch_or(kCertH1, std::memory_order_relaxed);
            for (uint32_t k = 1; k <= cnt; ++k) {
              const uint32_t s_prime = static_cast<uint32_t>((S - 1) - blk[k]);
              deg_B[s_prime].fetch_add(1u, std::memory_order_relaxed);
            }
          }
        },
        config.interrupt);

    std::vector<size_t> block_words(s_row_workers, 0);
    cubicalripser::parallel_blocks(
        S, s_row_workers,
        [&](unsigned worker, size_t begin, size_t end) {
          size_t words = 0;
          for (size_t sp = begin; sp < end; ++sp) {
            if ((sp & 0x3ffffu) == 0u)
              cubicalripser::check_interrupt(config.interrupt);
            const uint32_t d = deg_B[sp].load(std::memory_order_relaxed);
            if (d != 0)
              words += 1 + size_t{d} + coef_words<Field, Coef>(d);
          }
          block_words[worker] = words;
        },
        config.interrupt);
    std::vector<size_t> word_offsets(s_row_workers + 1, 0);
    for (unsigned w = 0; w < s_row_workers; ++w)
      word_offsets[w + 1] = word_offsets[w] + block_words[w];
    init_B_words.resize(word_offsets[s_row_workers]);
    uint32_t *const b_arena = init_B_words.data();
    std::atomic<const uint32_t *> *const sb = stored_B.get();
    cubicalripser::parallel_blocks(
        S, s_row_workers,
        [&, b_arena, sb, deg_B](unsigned worker, size_t begin, size_t end) {
          size_t cur_off = word_offsets[worker];
          for (size_t sp = begin; sp < end; ++sp) {
            if ((sp & 0x3ffffu) == 0u)
              cubicalripser::check_interrupt(config.interrupt);
            const uint32_t d = deg_B[sp].load(std::memory_order_relaxed);
            if (d == 0) {
              std::atomic_init(&sb[sp], static_cast<const uint32_t *>(kZeroColumn));
            } else {
              uint32_t *b = b_arena + cur_off;
              b[0] = d;
              std::atomic_init(&sb[sp], static_cast<const uint32_t *>(b));
              deg_B[sp].store(0u, std::memory_order_relaxed);
              cur_off += 1 + size_t{d} + coef_words<Field, Coef>(d);
            }
          }
        },
        config.interrupt);

    cubicalripser::parallel_blocks(
        E, e_workers,
        [&, sm, sb, deg_B](unsigned, size_t begin, size_t end) {
          for (size_t i = begin; i < end; ++i) {
            if ((i & 0x3fffu) == 0u)
              cubicalripser::check_interrupt(config.interrupt);
            const uint32_t *blk = sm[i].load(std::memory_order_relaxed);
            const uint32_t m_cnt = block_size(blk);
            if (m_cnt == 0)
              continue;
            const uint32_t e_prime = static_cast<uint32_t>((E - 1) - i);
            const uint32_t *m_coefs = blk + 1 + m_cnt;
            for (uint32_t k = 1; k <= m_cnt; ++k) {
              const uint32_t s_prime = static_cast<uint32_t>((S - 1) - blk[k]);
              uint32_t *b = const_cast<uint32_t *>(sb[s_prime].load(std::memory_order_relaxed));
              const uint32_t pos = deg_B[s_prime].fetch_add(1u, std::memory_order_relaxed);
              b[1 + pos] = e_prime;
              if constexpr (Field::has_coefficients) {
                store_coef_at<Coef>(b + 1 + b[0], pos, load_coef<Coef>(m_coefs, k - 1));
              }
            }
          }
        },
        config.interrupt);

    deg_buf.reset();
    stored_M.reset();
    std::vector<SplitReducer>().swap(reducers_M);

    cubicalripser::parallel_blocks(
        S, s_workers,
        [&, sb](unsigned, size_t begin, size_t end) {
          std::vector<std::pair<uint32_t, uint32_t>> big_buf;
          for (size_t sp = begin; sp < end; ++sp) {
            if ((sp & 0x3fffu) == 0u)
              cubicalripser::check_interrupt(config.interrupt);
            uint32_t *b = const_cast<uint32_t *>(sb[sp].load(std::memory_order_relaxed));
            const uint32_t cnt = b[0];
            if (cnt < 2)
              continue;
            if constexpr (!Field::has_coefficients) {
              if (cnt <= 32) {
                for (uint32_t a = 2; a <= cnt; ++a) {
                  const uint32_t cur = b[a];
                  uint32_t j = a;
                  while (j > 1 && b[j - 1] < cur) {
                    b[j] = b[j - 1];
                    --j;
                  }
                  b[j] = cur;
                }
              } else {
                std::sort(b + 1, b + 1 + cnt,
                          [](uint32_t x, uint32_t y) { return x > y; });
              }
            } else {
              uint32_t *c_ptr = b + 1 + cnt;
              if (cnt <= 32) {
                uint32_t r_buf[32], c_buf[32];
                for (uint32_t k = 0; k < cnt; ++k) {
                  r_buf[k] = b[1 + k];
                  c_buf[k] = load_coef<Coef>(c_ptr, k);
                }
                for (uint32_t a = 1; a < cnt; ++a) {
                  const uint32_t cr = r_buf[a], cc = c_buf[a];
                  uint32_t j = a;
                  while (j > 0 && r_buf[j - 1] < cr) {
                    r_buf[j] = r_buf[j - 1];
                    c_buf[j] = c_buf[j - 1];
                    --j;
                  }
                  r_buf[j] = cr;
                  c_buf[j] = cc;
                }
                for (uint32_t k = 0; k < cnt; ++k) {
                  b[1 + k] = r_buf[k];
                  store_coef_at<Coef>(c_ptr, k, c_buf[k]);
                }
              } else {
                big_buf.resize(cnt);
                for (uint32_t k = 0; k < cnt; ++k)
                  big_buf[k] = {b[1 + k], load_coef<Coef>(c_ptr, k)};
                std::sort(big_buf.begin(), big_buf.end(),
                          [](const auto &x, const auto &y) { return x.first > y.first; });
                for (uint32_t k = 0; k < cnt; ++k) {
                  b[1 + k] = big_buf[k].first;
                  store_coef_at<Coef>(c_ptr, k, big_buf[k].second);
                }
              }
            }
          }
        },
        config.interrupt);
  }
  lap("B transpose");

  // --- Phase 3: Build top forest and expand D^2 on non-CertH1 squares ---
  build_forest<T>();
  const std::vector<Cube> &facets = critical[3];
  const unsigned f_row_workers =
      cubicalripser::worker_count(config.num_threads, F, size_t{1} << 14);
  const uint8_t *const fac_mask = up[3].data(); // packed: low=up(merging), high=down

  auto coboundary_2 = [&, fac_mask, origin](const Cube &cell, CachedColumn &out,
                                            bool &has_apparent) {
    out.clear();
    has_apparent = false;
    const Cube at = plain(cell);
    const uint8_t m = at.m();
    const double *p = g.cell_ptr(at.x(), at.y(), at.z(), at.w());
    const CellTables &around = tables[first_of(at)];
    const Neighbor *c = around.coface[2][m];
    const uint64_t *step = around.coface_step[2][m];
    const int count = around.coface_count[2][m];
    for (int idx = 0; idx < count; ++idx) {
      const double *pc = p + c[idx].delta;
      const size_t off = static_cast<size_t>(pc - origin);
      const uint8_t bit = static_cast<uint8_t>(1u << c[idx].type);
      const uint8_t mbyte = fac_mask[off];
      if (mbyte & bit)
        continue;
      const double b = cells.birth(pc, 3, c[idx].type);
      if (b < threshold) {
        out.emplace_back(b, cell.index + step[idx]);
        if (mbyte & static_cast<uint8_t>(bit << 4))
          has_apparent = true;
      }
    }
  };
  auto apparent_3 = [&, fac_mask, origin](const Cube &row) {
    const Cube at = plain(row);
    return ((fac_mask[g.cell_ptr(at.x(), at.y(), at.z(), at.w()) - origin] >> (at.m() + 4u)) &
            1u) != 0u;
  };
  auto owner_of_3 = [&](const Cube &row) {
    const Cube at = plain(row);
    const uint8_t m = at.m();
    const uint8_t last = last_of(at);
    const double *p = g.cell_ptr(at.x(), at.y(), at.z(), at.w());
    const CellTables &around = tables[last];
    const Neighbor *f = around.facet[3][m];
    const int count = around.facet_count[3][m];
    for (int idx = 0; idx < count; ++idx) {
      const double fb = cells.birth(p + f[idx].delta, 2, f[idx].type);
      if (fb == row.birth)
        return Cube(fb, row.index + around.facet_step[3][m][idx]);
    }
    return Cube();
  };

  RankMap rank3(facets, f_row_workers, [&, fac_mask](const Cube &c) {
    return ((fac_mask[position(c)] >> plain(c).m()) & 1u) == 0u;
  });
  lap("H2 rows");

  std::vector<SplitReducer> reducers_N(s_workers);
  std::unique_ptr<std::atomic<const uint32_t *>[]> stored_N(
      new std::atomic<const uint32_t *>[S]);
  uint64_t total_cut_N = 0;
  {
    std::unique_ptr<std::atomic<uint32_t>[]> first_sq_buf(new std::atomic<uint32_t>[F]);
    std::atomic<uint32_t> *const first_sq = first_sq_buf.get();
    cubicalripser::parallel_blocks(
        F, f_row_workers,
        [this, first_sq](unsigned, size_t begin, size_t end) {
          for (size_t f = begin; f < end; ++f) {
            if ((f & 0x3ffffu) == 0u)
              cubicalripser::check_interrupt(config.interrupt);
            std::atomic_init(&first_sq[f], kNoCell);
          }
        },
        config.interrupt);

    const uint32_t budget = expansion_budget();
    std::atomic<size_t> next{0};
    constexpr size_t kChunk = 256;
    cubicalripser::parallel_blocks(
        s_workers, s_workers,
        [&](unsigned worker, size_t, size_t) {
          SplitReducer &w = reducers_N[worker];
          Field field;
          field.set_up(g, 2, 0);
          typename Field::Heap heap;
          CachedColumn batch;
          std::vector<uint64_t> keys;
          std::vector<uint32_t> key_coefs;
          std::vector<uint32_t> found;
          struct Pending {
            size_t end;
            const Stored *tail;
          };
          std::vector<Pending> pending;
          uint64_t replaced = 0, cells_cnt = 0, cut = 0;
          auto pop = [&heap, &field](Entry &row) {
            row = heap.top();
            heap.pop();
            typename Field::Sum sum = field.accumulate(typename Field::Sum(0), row);
            while (!heap.empty() && Field::cube(heap.top()).index == Field::cube(row).index) {
              sum = field.accumulate(sum, heap.top());
              heap.pop();
            }
            row = field.entry(Field::cube(row), sum);
            return field.nonzero(sum);
          };
          for (;;) {
            cubicalripser::check_interrupt(config.interrupt);
            const size_t begin = next.fetch_add(kChunk);
            if (begin >= S)
              break;
            const size_t end = std::min(S, begin + kChunk);
            keys.clear();
            key_coefs.clear();
            pending.clear();
            for (size_t s = begin; s < end; ++s) {
              if ((sq_state[s].load(std::memory_order_relaxed) & kCertH1) != 0u) {
                pending.push_back({keys.size(), nullptr});
                continue;
              }
              bool has_apparent = false;
              coboundary_2(squares[s], batch, has_apparent);
              if (!has_apparent) {
                field.reset();
                for (size_t a = 1; a < batch.size(); ++a) {
                  const Cube cur = batch[a];
                  size_t b = a;
                  while (b > 0 && cur.birth < batch[b - 1].birth) {
                    batch[b] = batch[b - 1];
                    --b;
                  }
                  batch[b] = cur;
                }
                for (const Cube &c : batch) {
                  keys.push_back(c.index);
                  if constexpr (Field::has_coefficients)
                    key_coefs.push_back(Field::coef(field.term(squares[s], c)));
                }
                pending.push_back({keys.size(), nullptr});
                continue;
              }
              heap.clear();
              field.reset();
              for (const Cube &c : batch)
                heap.push(field.term(squares[s], c));
              const size_t first = keys.size();
              const Stored *tail = nullptr;
              uint32_t passed = 0;
              Entry lead;
              while (!heap.empty()) {
                if (!pop(lead))
                  continue;
                const Cube &cell = Field::cube(lead);
                if (!apparent_3(cell)) {
                  keys.push_back(cell.index);
                  if constexpr (Field::has_coefficients)
                    key_coefs.push_back(Field::coef(lead));
                  continue;
                }
                if (passed >= budget && keys.size() != first) {
                  Stored rest(1, lead);
                  Entry row;
                  while (!heap.empty()) {
                    if (pop(row))
                      rest.push_back(row);
                  }
                  w.tails.push_back(std::move(rest));
                  tail = &w.tails.back();
                  ++cut;
                  break;
                }
                ++passed;
                const Cube face = owner_of_3(cell);
                bool ignored = false;
                coboundary_2(face, batch, ignored);
                field.cancel_by_face(lead, face);
                for (const Cube &c : batch) {
                  if (c.index != cell.index)
                    heap.push(field.term(face, c));
                }
              }
              replaced += passed;
              pending.push_back({keys.size(), tail});
            }
            found.resize(keys.size());
            for (const uint64_t key : keys)
              rank3.prefetch_slot(key);
            for (const uint64_t key : keys)
              rank3.prefetch_cell(key);
            for (size_t k = 0; k < keys.size(); ++k)
              found[k] = rank3.find(keys[k]);
            size_t at = 0;
            for (size_t s = begin; s < end; ++s) {
              const Pending &pd = pending[s - begin];
              const uint32_t count = static_cast<uint32_t>(pd.end - at);
              const uint32_t *block = kZeroColumn;
              if (count != 0) {
                const uint32_t s_u32 = static_cast<uint32_t>(s);
                for (size_t k = at; k < pd.end; ++k) {
                  const uint32_t fr = found[k];
                  uint32_t cur = first_sq[fr].load(std::memory_order_relaxed);
                  while (s_u32 < cur &&
                         !first_sq[fr].compare_exchange_weak(cur, s_u32,
                                                             std::memory_order_relaxed)) {
                  }
                }
                const size_t words = size_t{count} + coef_words<Field, Coef>(count);
                uint32_t *b =
                    w.arena.allocate(1 + words + (pd.tail != nullptr ? kTailWords : 0));
                b[0] = count | (pd.tail != nullptr ? kTailFlag : 0u);
                std::copy(found.begin() + at, found.begin() + pd.end, b + 1);
                if constexpr (Field::has_coefficients)
                  store_coefs<Coef>(b + 1 + count, key_coefs, at, pd.end);
                if (pd.tail != nullptr)
                  std::memcpy(b + 1 + words, &pd.tail, sizeof(pd.tail));
                block = b;
              }
              std::atomic_init(&stored_N[s], block);
              at = pd.end;
            }
            cells_cnt += keys.size();
          }
          w.replaced = replaced;
          w.cells_cnt = cells_cnt;
          w.cut = cut;
        },
        config.interrupt);

    for (const SplitReducer &w : reducers_N)
      total_cut_N += w.cut;
    if (total_cut_N == 0) {
      rank3.release();
      up[3].release();
      down[3].release();
      cubicalripser::parallel_blocks(
          F, f_row_workers,
          [this, first_sq, sq_state](unsigned, size_t begin, size_t end) {
            for (size_t f = begin; f < end; ++f) {
              if ((f & 0x3ffffu) == 0u)
                cubicalripser::check_interrupt(config.interrupt);
              const uint32_t s = first_sq[f].load(std::memory_order_relaxed);
              if (s != kNoCell)
                sq_state[s].fetch_or(kCertH2, std::memory_order_relaxed);
            }
          },
          config.interrupt);
    }
  }
  lap("H2 expand");

  // --- Phase 4: Four-step split lock-free parallel square reduction ---
  const unsigned e_row_workers =
      cubicalripser::worker_count(config.num_threads, E, size_t{1} << 14);
  std::unique_ptr<std::atomic<uint32_t>[]> owners_B_buf(new std::atomic<uint32_t>[E]);
  std::atomic<uint32_t> *const owners_B = owners_B_buf.get();
  cubicalripser::parallel_blocks(
      E, e_row_workers,
      [this, owners_B](unsigned, size_t begin, size_t end) {
        for (size_t e = begin; e < end; ++e) {
          if ((e & 0x3ffffu) == 0u)
            cubicalripser::check_interrupt(config.interrupt);
          std::atomic_init(&owners_B[e], kNoCell);
        }
      },
      config.interrupt);

  owner_size = F;
  owner.reset(new std::atomic<uint32_t>[F]);
  std::atomic<uint32_t> *const owners_N = owner.get();
  cubicalripser::parallel_blocks(
      F, f_row_workers,
      [this, owners_N](unsigned, size_t begin, size_t end) {
        for (size_t f = begin; f < end; ++f) {
          if ((f & 0x3ffffu) == 0u)
            cubicalripser::check_interrupt(config.interrupt);
          std::atomic_init(&owners_N[f], kNoCell);
        }
      },
      config.interrupt);

  std::vector<SplitReducer> reducers_B(s_workers);
  cubicalripser::parallel_blocks(
      s_workers, s_workers, [&](unsigned worker, size_t, size_t) {
        Field field_B;
        field_B.set_up(g, 1, 0);
        reducers_B[worker].work.set_up(E, field_B);
        Field field_N;
        field_N.set_up(g, 2, 0);
        reducers_N[worker].work.set_up(F, field_N);
        if (total_cut_N > 0)
          reducers_N[worker].lazy.set_up(g, 2, 0);
      });

  auto unused_lazy = [](SplitReducer &w) -> uint32_t { return w.work.max(); };
  auto reduce_B_range = [&](size_t col_begin, size_t col_end, uint8_t skip_mask) {
    run_matrix_reduce(
        std::false_type{}, col_begin, col_end, s_workers, owners_B, stored_B.get(), reducers_B,
        [sq_state, S, skip_mask](size_t sp) {
          return (sq_state[(S - 1) - sp].load(std::memory_order_relaxed) & skip_mask) != 0u;
        },
        unused_lazy);
  };

  auto lead_N = [&](SplitReducer &w) -> uint32_t {
    const CubeComparator earlier_column;
    for (;;) {
      const uint32_t r = w.work.max();
      if (!w.lazy_active)
        return r;
      const Cube h = w.lazy.pop_pivot();
      if (h.index == NONE) {
        w.lazy_active = false;
        return r;
      }
      if (apparent_3(h)) {
        if (r != kNoCell && earlier_column(h, facets[r])) {
          w.lazy.unpop();
          return r;
        }
        const Cube face = owner_of_3(h);
        bool ignored = false;
        coboundary_2(face, w.batch, ignored);
        w.lazy.cancel_held_by(face);
        w.lazy.add_fresh(face, w.batch);
        continue;
      }
      const uint32_t rh = rank3.find(h.index);
      if (r != kNoCell && rh < r) {
        w.lazy.unpop();
        return r;
      }
      if constexpr (Field::has_coefficients) {
        const uint32_t c = w.lazy.held_coef();
        w.lazy.drop();
        w.work.add(rh, c);
      } else {
        w.lazy.drop();
        w.work.toggle(rh);
      }
    }
  };
  auto reduce_N_range = [&](size_t col_begin, size_t col_end, uint8_t skip_mask) {
    auto skip_fn = [sq_state, skip_mask](size_t s) {
      return (sq_state[s].load(std::memory_order_relaxed) & skip_mask) != 0u;
    };
    if (total_cut_N > 0) {
      run_matrix_reduce(std::true_type{}, col_begin, col_end, s_workers, owners_N,
                        stored_N.get(), reducers_N, skip_fn, lead_N);
    } else {
      run_matrix_reduce(std::false_type{}, col_begin, col_end, s_workers, owners_N,
                        stored_N.get(), reducers_N, skip_fn, unused_lazy);
    }
  };

  // Choose the split point in B order (oldest -> youngest square).  Continuous
  // and finely quantized filtrations favor S / 3; coarsely quantized filtrations
  // (detected in O(S / 32) by a broad equal-birth plateau around E) favor
  // max(E, S / 2) so Step 2 (D^2) does not reduce a large uncleared plateau.
  size_t raw_cut = S / 3;
  if (S >= 64) {
    const size_t target = std::min(E, S - 1);
    const double b_at = squares[(S - 1) - target].birth;
    const size_t cap = S / 32;
    size_t span = 1;
    for (size_t hi = target + 1; hi < S && span < cap && squares[(S - 1) - hi].birth == b_at; ++hi)
      ++span;
    for (size_t lo = target; lo > 0 && span < cap && squares[(S - 1) - (lo - 1)].birth == b_at;
         --lo)
      ++span;
    if (span >= cap)
      raw_cut = std::max(E, S / 2);
  }
  const size_t cut_B =
      S < 2 ? S : std::clamp<size_t>(raw_cut, size_t{1}, S - 1);
  const size_t cut_N = S - cut_B;

  // Step 1: B prefix [0, cut_B) (oldest squares), skipping certified H_2 columns.
  // Its owners have jp < cut_B, i.e. s >= cut_N, outside Step 2's [0, cut_N) range.
  reduce_B_range(0, cut_B, kCertH2);

  // Step 2: D^2 prefix [0, cut_N) (complementary youngest squares), skipping H_1 destroyers.
  reduce_N_range(0, cut_N, kCertH1);
  cubicalripser::parallel_blocks(
      F, f_row_workers,
      [this, owners_N, sq_state](unsigned, size_t begin, size_t end) {
        for (size_t f = begin; f < end; ++f) {
          if ((f & 0x3ffffu) == 0u)
            cubicalripser::check_interrupt(config.interrupt);
          const uint32_t s = owners_N[f].load(std::memory_order_relaxed);
          if (s != kNoCell)
            sq_state[s].fetch_or(kPairedH2, std::memory_order_relaxed);
        }
      },
      config.interrupt);

  // Step 3: Finish B suffix [cut_B, S), cleared by all finalized Step 2 H_2 pivots.
  reduce_B_range(cut_B, S, static_cast<uint8_t>(kCertH2 | kPairedH2));

  uint64_t b_additions = 0, b_taken = 0, b_direct = 0;
  for (const SplitReducer &w : reducers_B) {
    b_direct += w.direct;
    b_additions += w.additions;
    b_taken += w.taken;
  }
  // Free B's reduced-column arenas and transpose buffer before allocating h1_low.
  std::vector<SplitReducer>().swap(reducers_B);
  stored_B.reset();
  std::vector<uint32_t>().swap(init_B_words);

  std::vector<uint32_t> h1_low(E, kNoCell);
  {
    uint32_t *const h1_ptr = h1_low.data();
    cubicalripser::parallel_blocks(
        E, e_row_workers,
        [this, owners_B, sq_state, h1_ptr, E, S](unsigned, size_t begin, size_t end) {
          for (size_t ep = begin; ep < end; ++ep) {
            if ((ep & 0x3ffffu) == 0u)
              cubicalripser::check_interrupt(config.interrupt);
            const uint32_t jp = owners_B[ep].load(std::memory_order_relaxed);
            if (jp != kNoCell) {
              const uint32_t s = static_cast<uint32_t>((S - 1) - jp);
              h1_ptr[(E - 1) - ep] = s;
              sq_state[s].fetch_or(kPairedH1, std::memory_order_relaxed);
            }
          }
        },
        config.interrupt);
  }
  owners_B_buf.reset();

  // Step 4: Finish D^2 suffix [cut_N, S), cleared by all finalized H_1 pivots.
  reduce_N_range(cut_N, S, static_cast<uint8_t>(kCertH1 | kPairedH1));

  uint64_t n_additions = 0, n_taken = 0, n_direct = 0;
  for (const SplitReducer &w : reducers_N) {
    n_direct += w.direct;
    n_additions += w.additions;
    n_taken += w.taken;
  }
  if (config.verbose) {
    std::cout << "# 4D split D1 cuts: 0, D2 cuts: " << total_cut_N << std::endl;
    std::cout << "# 4D split B+N direct: " << (b_direct + n_direct)
              << ", additions: " << (b_additions + n_additions) << " ("
              << (b_taken + n_taken) << " taken)" << std::endl;
  }
  std::vector<SplitReducer>().swap(reducers_N);
  stored_N.reset();
  rank3.release();
  up[3].release();
  down[3].release();

  h2_low.assign(S, kNoCell);
  {
    uint32_t *const h2_ptr = h2_low.data();
    cubicalripser::parallel_blocks(
        S, s_row_workers,
        [this, sq_state, h2_ptr](unsigned, size_t begin, size_t end) {
          for (size_t s = begin; s < end; ++s) {
            if ((s & 0x3ffffu) == 0u)
              cubicalripser::check_interrupt(config.interrupt);
            if ((sq_state[s].load(std::memory_order_relaxed) & kPairedH1) != 0u)
              h2_ptr[s] = kClearedByH1;
          }
        },
        config.interrupt);
    cubicalripser::parallel_blocks(
        F, f_row_workers,
        [this, owners_N, h2_ptr](unsigned, size_t begin, size_t end) {
          for (size_t f = begin; f < end; ++f) {
            if ((f & 0x3ffffu) == 0u)
              cubicalripser::check_interrupt(config.interrupt);
            const uint32_t s = owners_N[f].load(std::memory_order_relaxed);
            if (s != kNoCell)
              h2_ptr[s] = static_cast<uint32_t>(f);
          }
        },
        config.interrupt);
  }
  if (maxdim == 2)
    owner.reset();
  sq_state_buf.reset();
  h2_ready = true;
  lap("4D split reduce");

  emit_pairs_from_low(1, columns, squares, h1_low);
  std::vector<uint32_t>().swap(h1_low);
  std::vector<Cube>().swap(columns);
  lap("H1 pairs");
}

template <bool T> void CriticalPairs::Impl::dimension(uint8_t dim) {
  if (dim == top) {
    torus_class<T>();
    return;
  }
  if (dim + 1 == top) {
    top_dimension<T>();
    return;
  }
  if (top == 4 && dim == 2 && h2_ready) {
    emit_stashed_h2();
    return;
  }
  if (dim > 1)
    assemble(dim);
  if constexpr (!T) {
    if (top == 4 && dim == 1 && maxdim >= 2) {
      if (config.modulus == 2)
        reduce_4d_split<T, F2, void>();
      else if (config.modulus < (1u << 8))
        reduce_4d_split<T, Fp, uint8_t>();
      else if (config.modulus < (1u << 16))
        reduce_4d_split<T, Fp, uint16_t>();
      else
        reduce_4d_split<T, Fp, uint32_t>();
      std::vector<Cube>().swap(columns);
      return;
    }
  }
  if (dim + 2 == top)
    build_forest<T>(); // its merging cells are rows this reduction drops
  if (config.modulus == 2)
    reduce<T, F2, void>(dim);
  else if (config.modulus < (1u << 8))
    reduce<T, Fp, uint8_t>(dim);
  else if (config.modulus < (1u << 16))
    reduce<T, Fp, uint16_t>(dim);
  else
    reduce<T, Fp, uint32_t>(dim);
  std::vector<Cube>().swap(columns);
}

bool CriticalPairs::supports(const DenseCubicalGrids &dcg) {
  if (dcg.dim < 3)
    return false;
  // Cells are numbered in 32 bits by their position in the padded array.
  const uint64_t padded = static_cast<uint64_t>(dcg.ax + 2) * (dcg.ay + 2) *
                          (dcg.az + 2) * (dcg.dim == 4 ? dcg.aw + 2 : 1);
  return padded < std::numeric_limits<uint32_t>::max();
}

CriticalPairs::CriticalPairs(DenseCubicalGrids &dcg, std::vector<WritePairs> &pairs)
    : impl(std::make_unique<Impl>(dcg, &pairs, nullptr, dcg.config->maxdim)) {}

CriticalPairs::CriticalPairs(DenseCubicalGrids &dcg, std::vector<CellPair> &pairs, int maxdim,
                             std::vector<Cube> *creators_dim2)
    : impl(std::make_unique<Impl>(dcg, nullptr, &pairs, maxdim, creators_dim2)) {}

CriticalPairs::~CriticalPairs() = default;

bool CriticalPairs::dimension0(std::vector<Cube> *windings) {
  return impl->config.tconstruction ? impl->dimension0<true>(windings)
                                    : impl->dimension0<false>(windings);
}

void CriticalPairs::dimension(uint8_t dim) {
  if (impl->config.tconstruction)
    impl->dimension<true>(dim);
  else
    impl->dimension<false>(dim);
}
