/* critical_pairs.cpp

Persistence of a 3D or 4D grid from the cells that apparent pairs leave
unpaired (experimental).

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
  reduced column is kept, as 4 bytes a row.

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
#include "parallel.h"
#include "radix_sort.h"
#include "write_pairs.h"

namespace {

constexpr int kMaxNeighbors = 8;
// Cells are numbered by the position of their anchor value in the padded
// array.  Position 0 holds padding and stands for the cells outside the
// complex.
constexpr uint32_t kOutside = 0;
// Position 1 holds padding too: a link to it leads outside the complex.
constexpr uint32_t kOutsideLink = 1;
constexpr uint32_t kNoCell = std::numeric_limits<uint32_t>::max();

// A cofacet or facet of a cell.
struct Neighbor {
  int64_t delta; // step in the padded array from the cell's anchor value
  int8_t off[4]; // the same step in grid coordinates
  uint8_t type;
};

// The cofacets of every cell type in the order the reduction enumerates them
// (decreasing packed index), and the facets by increasing packed index.
struct CellTables {
  uint8_t top = 0; // the grid's dimension
  uint8_t types[5] = {0, 0, 0, 0, 0};
  uint8_t coface_count[5][cubical_cells::kMaxTypes] = {};
  Neighbor coface[5][cubical_cells::kMaxTypes][kMaxNeighbors] = {};
  uint8_t facet_count[5][cubical_cells::kMaxTypes] = {};
  Neighbor facet[5][cubical_cells::kMaxTypes][kMaxNeighbors] = {};

  explicit CellTables(const DenseCubicalGrids &g) {
    const bool four_d = g.dim == 4;
    top = four_d ? 4 : 3;
    for (uint8_t k = 0; k <= top; ++k)
      types[k] = cubical_cells::type_count(four_d, k);
    for (uint8_t k = 0; k < top; ++k) {
      for (uint8_t m = 0; m < types[k]; ++m) {
        uint8_t count = 0;
        const int8_t (*rows)[5] = cubical_cells::coface_table(four_d, k, m, count);
        coface_count[k][m] = count;
        for (uint8_t i = 0; i < count; ++i) {
          Neighbor &c = coface[k][m][i];
          c.delta = 0;
          for (int a = 0; a < 4; ++a) {
            c.off[a] = rows[i][a];
            c.delta += rows[i][a] * g.stride(a);
          }
          c.type = static_cast<uint8_t>(rows[i][4]);
        }
      }
    }
    for (uint8_t k = 1; k <= top; ++k) {
      for (uint8_t m = 0; m < types[k]; ++m) {
        const uint8_t axes = cubical_cells::axes_of(four_d, k, m);
        uint8_t count = 0;
        for (int a = 0; a < 4; ++a) {
          if (((axes >> a) & 1) == 0)
            continue;
          const uint8_t type = cubical_cells::type_of(
              four_d, static_cast<uint8_t>(k - 1),
              static_cast<uint8_t>(axes & ~(1u << a)));
          for (int8_t shift = 0; shift < 2; ++shift) {
            Neighbor &f = facet[k][m][count++];
            f.delta = shift * g.stride(a);
            f.off[0] = f.off[1] = f.off[2] = f.off[3] = 0;
            f.off[a] = shift;
            f.type = type;
          }
        }
        facet_count[k][m] = count;
        // Facets of one type differ by a step forward on one axis, which
        // raises the packed index.
        std::stable_sort(facet[k][m], facet[k][m] + count,
                         [](const Neighbor &a, const Neighbor &b) {
                           return a.type < b.type;
                         });
      }
    }
  }
};

// Births and apparent pairs, read from the padded array.  A cell is given by
// the pointer p to its anchor value, its dimension k and its type m.
template <bool T> class Cells {
public:
  Cells(const DenseCubicalGrids &grid, const CellTables &tables)
      : g(grid), tb(tables) {}

  double birth(const double *p, uint8_t k, uint8_t m) const {
    return DenseCubicalGrids::fold_stencil<T>(p, g.stencil(k, m));
  }

  // The youngest facet of a cell of dimension k >= 1, as its position in the
  // facet table, and its birth.
  int youngest_facet(const double *p, uint8_t k, uint8_t m, double &b) const {
    const Neighbor *f = tb.facet[k][m];
    const int count = tb.facet_count[k][m];
    const uint8_t fk = static_cast<uint8_t>(k - 1);
    int best = 0;
    b = birth(p + f[0].delta, fk, f[0].type);
    for (int i = 1; i < count; ++i) {
      const double c = birth(p + f[i].delta, fk, f[i].type);
      if (c > b) {
        b = c;
        best = i;
      }
    }
    return best;
  }

  // The oldest cofacet of a cell born at b, when it is born at b too: its
  // position in the coface table, or -1.
  int oldest_coface_at(const double *p, uint8_t k, uint8_t m, double b) const {
    const Neighbor *c = tb.coface[k][m];
    const int count = tb.coface_count[k][m];
    const uint8_t ck = static_cast<uint8_t>(k + 1);
    for (int i = 0; i < count; ++i) {
      if (birth(p + c[i].delta, ck, c[i].type) == b)
        return i;
    }
    return -1;
  }

  // The oldest cofacet born below `limit`, as its position in the coface
  // table, and its birth; -1 when there is none.
  int oldest_coface(const double *p, uint8_t k, uint8_t m, double limit,
                    double &b) const {
    const Neighbor *c = tb.coface[k][m];
    const int count = tb.coface_count[k][m];
    const uint8_t ck = static_cast<uint8_t>(k + 1);
    int best = -1;
    b = limit;
    for (int i = 0; i < count; ++i) {
      const double cb = birth(p + c[i].delta, ck, c[i].type);
      if (cb < b) {
        b = cb;
        best = i;
      }
    }
    return best;
  }

  // The cofacet that forms an apparent pair with the cell, as its position
  // in the coface table, or -1.
  int up_partner(const double *p, uint8_t k, uint8_t m, double b) const {
    const int c = oldest_coface_at(p, k, m, b);
    if (c < 0)
      return -1;
    const Neighbor &cf = tb.coface[k][m][c];
    const double *q = p + cf.delta;
    double fb;
    const Neighbor &f =
        tb.facet[k + 1][cf.type][youngest_facet(q, static_cast<uint8_t>(k + 1), cf.type, fb)];
    return (f.type == m && q + f.delta == p) ? c : -1;
  }

private:
  const DenseCubicalGrids &g;
  const CellTables &tb;
};

// One byte per position of the padded array.
class Mask {
public:
  // Allocates the bytes and clears them on `workers` threads.
  void clear(size_t size, unsigned workers) {
    bytes.reset(new uint8_t[size]);
    uint8_t *const b = bytes.get();
    cubicalripser::parallel_blocks(size, workers, [b](unsigned, size_t begin, size_t end) {
      std::memset(b + begin, 0, end - begin);
    });
  }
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

inline const CachedColumn *block_tail(const uint32_t *block) {
  if ((block[0] & kTailFlag) == 0u)
    return nullptr;
  const CachedColumn *tail;
  std::memcpy(&tail, block + 1 + block_size(block), sizeof(tail));
  return tail;
}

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

// The root of x in a union-find on one thread.
inline uint32_t root_of(uint32_t *up, uint32_t x) {
  while (up[x] != x) {
    up[x] = up[up[x]];
    x = up[x];
  }
  return x;
}

// The working column of compute_pairs.cpp (see there).
void xor_merge_descending(const Cube *a, const Cube *a_end, const Cube *b,
                          const Cube *b_end, CachedColumn &out) {
  const CubeComparator less;
  while (a != a_end && b != b_end) {
    if (a->index == b->index) {
      ++a;
      ++b;
    } else if (less(*b, *a)) {
      out.push_back(*a++);
    } else {
      out.push_back(*b++);
    }
  }
  out.insert(out.end(), a, a_end);
  out.insert(out.end(), b, b_end);
}

class LazyColumn {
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
  void reserve(size_t n) { fresh.reserve(n); }

  void clear() {
    fresh.clear();
    spans.clear();
    heads.clear();
    held = Cube();
  }

  // A column in pivot order, which must outlive the working column.
  void add_run(const Cube *begin, const Cube *end) {
    if (held.index != NONE) {
      fresh.push(held);
      held = Cube();
    }
    push_span(begin, end);
  }

  // A column in pivot order whose first cell is the pivot just popped.
  void add_cached(const Cube *column, size_t size) {
    held = Cube(); // column[0] cancels it
    push_span(column + 1, column + size);
  }

  void add_fresh(const CachedColumn &cubes) {
    bool holding = held.index != NONE;
    for (const auto &cube : cubes) {
      if (holding && cube.index == held.index) {
        holding = false;
      } else {
        fresh.push(cube);
      }
    }
    if (holding) {
      fresh.push(held);
    }
    held = Cube();
  }

  // Puts the cell that pop_pivot gave back.
  void unpop() {
    if (held.index != NONE) {
      fresh.push(held);
      held = Cube();
    }
  }

  // Forgets the cell that pop_pivot gave.
  void drop() { held = Cube(); }

  Cube pop_pivot() {
    const CubeComparator less;
    const CursorLess cursor_less;
    while (!fresh.empty() || !heads.empty()) {
      const Cube top = (heads.empty() || (!fresh.empty() &&
                                          !less(fresh.top(), heads.front().head)))
                           ? fresh.top()
                           : heads.front().head;
      unsigned count = 0;
      while (!fresh.empty() && fresh.top().index == top.index) {
        fresh.pop();
        ++count;
      }
      while (!heads.empty() && heads.front().head.index == top.index) {
        const uint32_t s = heads.front().span;
        std::pop_heap(heads.begin(), heads.end(), cursor_less);
        heads.pop_back();
        ++count;
        auto &span = spans[s];
        if (++span.first != span.second) {
          heads.push_back({*span.first, s});
          std::push_heap(heads.begin(), heads.end(), cursor_less);
        }
      }
      if ((count & 1U) != 0U) {
        held = top;
        return held;
      }
    }
    held = Cube();
    return held;
  }

  CachedColumn reduced(CachedColumn &runs, CachedColumn &runs_tmp,
                       std::vector<size_t> &ends, std::vector<size_t> &ends_tmp) {
    std::vector<Cube> &items = fresh.container();
    const CubeComparator less;
    std::sort(items.begin(), items.end(),
              [&less](const Cube &a, const Cube &b) { return less(b, a); });
    runs.clear();
    ends.clear();
    if (held.index != NONE) {
      runs.push_back(held);
    }
    for (size_t k = 0; k < items.size();) {
      if (k + 1 < items.size() && items[k].index == items[k + 1].index) {
        k += 2;
      } else {
        runs.push_back(items[k++]);
      }
    }
    items.clear();
    ends.push_back(runs.size());
    for (const auto &span : spans) {
      if (span.first != span.second) {
        runs.insert(runs.end(), span.first, span.second);
        ends.push_back(runs.size());
      }
    }
    while (ends.size() > 1) {
      runs_tmp.clear();
      ends_tmp.clear();
      size_t start = 0;
      size_t r = 0;
      for (; r + 1 < ends.size(); r += 2) {
        xor_merge_descending(runs.data() + start, runs.data() + ends[r],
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
    CachedColumn column(runs.begin(), runs.end());
    if (runs.capacity() > (1U << 16) || runs_tmp.capacity() > (1U << 16)) {
      CachedColumn().swap(runs);
      CachedColumn().swap(runs_tmp);
    }
    return column;
  }

private:
  void push_span(const Cube *begin, const Cube *end) {
    if (begin == end)
      return;
    spans.emplace_back(begin, end);
    heads.push_back({*begin, static_cast<uint32_t>(spans.size() - 1)});
    std::push_heap(heads.begin(), heads.end(), CursorLess());
  }

  CubeQue fresh;
  std::vector<std::pair<const Cube *, const Cube *>> spans;
  std::vector<Cursor> heads;
  Cube held;
};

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
  std::vector<WritePairs> &pairs;
  Config &config;
  const CellTables tb;
  const double *const base;
  int64_t stride[4];
  size_t padded; // at least the length of the padded array

  // Apparent pairs among the cells of dimension 1 to pair_dim, as one byte
  // per position and dimension: bit m of up[k] marks the k-cell of type m
  // paired with a cofacet (for the facets of the top cells also one that
  // merges two components), of down[k] one paired with a facet.
  uint8_t pair_dim = 0;
  Mask up[5], down[5];
  // Critical cells of the listed dimensions from 1, in column order.
  bool listed[5] = {false, false, false, false, false};
  std::vector<Cube> critical[5];

  // parent[v] is the other end of the edge the vertex v is in an apparent
  // pair with, or v itself for a critical vertex (set below the threshold
  // only).  The critical vertices are listed by increasing position.
  std::unique_ptr<std::atomic<uint32_t>[]> parent;
  std::vector<uint32_t> critical_vertices;
  uint64_t present = 0;    // vertices below the threshold
  uint32_t first_root = 0; // the root joint_pairs.cpp reports for one component

  // top_parent[t] is the other cofacet of the facet the top cell t is in an
  // apparent pair with (kOutsideLink when it has none), t itself for a
  // critical top cell, and kOutside at every other position.  The critical
  // top cells are listed by increasing position.
  std::unique_ptr<std::atomic<uint32_t>[]> top_parent;
  std::vector<uint32_t> critical_tops;
  // For each critical facet of the top cells, the top cell its column pairs
  // it with (kNoCell when the column is zero).
  std::vector<uint32_t> top_pivot;
  bool forest_built = false;

  std::vector<Cube> columns; // of the dimension being reduced
  // After a reduction, for each critical cell of the dimension above (by its
  // place in the list) the column it is the pivot of, or kNoCell.
  std::unique_ptr<std::atomic<uint32_t>[]> owner;
  size_t owner_size = 0;

  Impl(DenseCubicalGrids &grid, std::vector<WritePairs> &out)
      : g(grid), pairs(out), config(*grid.config), tb(grid),
        base(grid.dense->data()) {
    for (int a = 0; a < 4; ++a)
      stride[a] = grid.stride(a);
    padded = static_cast<size_t>(g.ax + 2) * static_cast<size_t>(stride[0]);
  }

  std::array<uint32_t, 4> coordinates(uint32_t position) const {
    std::array<uint32_t, 4> c{0, 0, 0, 0};
    uint64_t rest = position;
    for (int a = 0; a < tb.top; ++a) {
      c[a] = static_cast<uint32_t>(rest / static_cast<uint64_t>(stride[a])) - 1u;
      rest %= static_cast<uint64_t>(stride[a]);
    }
    return c;
  }

  uint64_t packed(uint32_t position) const {
    const auto c = coordinates(position);
    return Cube::pack(c[0], c[1], c[2], c[3], 0);
  }

  uint32_t position(const Cube &c) const {
    return static_cast<uint32_t>(g.cell_ptr(c.x(), c.y(), c.z(), c.w()) - base);
  }

  template <bool T> bool scan();
  template <bool T> bool dimension0();
  template <bool T> void build_forest();
  template <bool T> void top_dimension();
  template <bool T> void reduce(uint8_t dim);
  void assemble(uint8_t dim);
  template <bool T> void dimension(uint8_t dim);
};

// Marks the apparent pairs, sets the starting parents and lists the critical
// cells.  False when the input is left to the default computation.
template <bool T> bool CriticalPairs::Impl::scan() {
  const Cells<T> cells(g, tb);
  Lap lap(config.verbose);
  const double threshold = g.threshold;
  const uint8_t top = tb.top;
  const uint8_t maxdim = static_cast<uint8_t>(config.maxdim);
  // Pairs (k, k+1) are needed around every listed dimension.  The critical
  // cells are listed up to one dimension above the last one reduced: they
  // are the rows of that reduction.
  pair_dim = static_cast<uint8_t>(std::min<int>(maxdim + 1, top - 1));
  for (uint8_t k = 1; k < top; ++k)
    listed[k] = k <= pair_dim;
  const bool top_pairs = pair_dim == top - 1;

  parent.reset(new std::atomic<uint32_t>[padded]);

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
  const unsigned workers = std::min<unsigned>(
      cubicalripser::worker_count(config.num_threads, anchors, size_t{1} << 14),
      g.ax);
  std::vector<Output> outputs(workers);

  for (uint8_t k = 1; k <= pair_dim; ++k)
    up[k].clear(padded, workers);
  for (uint8_t k = 1; k <= pair_dim; ++k)
    down[k].clear(padded, workers);
  if (top_pairs) {
    // Every position leads outside until a top cell is found to be paired
    // or critical.
    top_parent.reset(new std::atomic<uint32_t>[padded]);
    std::atomic<uint32_t> *const tp = top_parent.get();
    cubicalripser::parallel_blocks(padded, workers,
                                   [tp](unsigned, size_t begin, size_t end) {
                                     for (size_t i = begin; i < end; ++i)
                                       tp[i].store(kOutside, std::memory_order_relaxed);
                                   });
  }

  lap("allocate");
  std::atomic<uint32_t> *const parents = parent.get();
  std::atomic<uint32_t> *const top_parents = top_parent.get();
  uint8_t *up_k[5], *down_k[5];
  for (int k = 0; k < 5; ++k) {
    up_k[k] = up[k].data();
    down_k[k] = down[k].data();
  }
  const double *const origin = base;
  const int64_t s0 = stride[0], s1 = stride[1], s2 = stride[2], s3 = stride[3];

  // Blocks of x: the padded array has x as its slowest axis.  A cofacet is
  // anchored at its facet's anchor or one step back on one axis, so only a
  // block's first slab marks cells of another block: those marks are kept
  // for later.
  cubicalripser::parallel_blocks(
      static_cast<size_t>(g.ax), workers,
      [&, parents, top_parents, origin, s0, s1, s2, s3](unsigned worker, size_t x_begin,
                                                        size_t x_end) {
        Output &out = outputs[worker];
        auto mark_down = [&](uint8_t k, uint32_t at, uint8_t type, bool foreign) {
          const uint8_t bit = static_cast<uint8_t>(1u << type);
          if (foreign)
            out.deferred.push_back({at, k, bit});
          else
            down_k[k][at] |= bit;
        };
        for (uint32_t x = static_cast<uint32_t>(x_begin); x < x_end; ++x) {
          const bool first_slab = worker != 0 && x == x_begin;
          const double *px = origin + static_cast<int64_t>(x + 1) * s0;
          for (uint32_t y = 0; y < g.ay; ++y) {
            const double *py = px + static_cast<int64_t>(y + 1) * s1;
            for (uint32_t z = 0; z < g.az; ++z) {
              const double *pz = py + static_cast<int64_t>(z + 1) * s2;
              for (uint32_t w = 0; w < g.aw; ++w) {
                const double *p = pz + static_cast<int64_t>(w + 1) * s3;
                const uint32_t q = static_cast<uint32_t>(p - origin);
                const double vb = cells.birth(p, 0, 0);
                if (vb < threshold) {
                  ++out.present;
                  const int c = cells.oldest_coface_at(p, 0, 0, vb);
                  if (!(vb > out.root_value)) {
                    double eb = vb;
                    int first = c;
                    if (first < 0)
                      first = cells.oldest_coface(p, 0, 0, threshold, eb);
                    if (first < 0) {
                      if (vb < out.root_value) {
                        out.root_value = vb;
                        out.root_edge_birth = std::numeric_limits<double>::infinity();
                        out.root_edge_index = 0;
                        out.root = q;
                      }
                    } else {
                      const Neighbor &e = tb.coface[0][0][first];
                      const uint64_t index = Cube::pack(
                          x + static_cast<uint32_t>(e.off[0]), y + static_cast<uint32_t>(e.off[1]),
                          z + static_cast<uint32_t>(e.off[2]), w + static_cast<uint32_t>(e.off[3]),
                          e.type);
                      if (vb < out.root_value || eb < out.root_edge_birth ||
                          (eb == out.root_edge_birth && index > out.root_edge_index)) {
                        out.root_value = vb;
                        out.root_edge_birth = eb;
                        out.root_edge_index = index;
                        // Two ends of the least value: the far end survives.
                        out.root = eb == vb ? static_cast<uint32_t>(q + e.delta + stride[e.type]) : q;
                      }
                    }
                  }
                  bool paired = false;
                  if (c >= 0) {
                    const Neighbor &e = tb.coface[0][0][c];
                    const double *pe = p + e.delta;
                    double fb;
                    const Neighbor &f = tb.facet[1][e.type][cells.youngest_facet(pe, 1, e.type, fb)];
                    if (pe + f.delta == p) {
                      paired = true;
                      // The edge is anchored at the vertex or one step back.
                      parents[q].store(
                          static_cast<uint32_t>(q + (e.delta != 0 ? e.delta : stride[e.type])),
                          std::memory_order_relaxed);
                      mark_down(1, static_cast<uint32_t>(q + e.delta), e.type,
                                first_slab && e.off[0] < 0);
                    }
                  }
                  if (!paired) {
                    parents[q].store(q, std::memory_order_relaxed);
                    out.critical_vertices.push_back(q);
                  }
                } else if (!T) {
                  continue; // the anchor is a vertex of every cell here
                }
                for (uint8_t k = 1; k <= pair_dim; ++k) {
                  for (uint8_t m = 0; m < tb.types[k]; ++m) {
                    const double b = cells.birth(p, k, m);
                    if (!(b < threshold))
                      continue;
                    const int c = cells.up_partner(p, k, m, b);
                    if (c < 0)
                      continue;
                    up_k[k][q] |= static_cast<uint8_t>(1u << m);
                    const Neighbor &cf = tb.coface[k][m][c];
                    const uint32_t at = static_cast<uint32_t>(q + cf.delta);
                    if (k + 1 == top) {
                      const Neighbor &other = tb.coface[k][m][1 - c];
                      top_parents[at].store(
                          cells.birth(p + other.delta, top, 0) < threshold
                              ? static_cast<uint32_t>(q + other.delta)
                              : kOutsideLink,
                          std::memory_order_relaxed);
                    } else if (k < pair_dim) {
                      mark_down(static_cast<uint8_t>(k + 1), at, cf.type,
                                first_slab && cf.off[0] < 0);
                    }
                  }
                }
              }
            }
          }
        }
      });
  for (const Output &out : outputs) {
    for (const Deferred &d : out.deferred)
      down_k[d.dim][d.position] |= d.bit;
  }
  lap("apparent pairs");

  // The critical cells: below the threshold and in no pair.
  cubicalripser::parallel_blocks(
      static_cast<size_t>(g.ax), workers,
      [&, top_parents, origin, s0, s1, s2, s3](unsigned worker, size_t x_begin, size_t x_end) {
        Output &out = outputs[worker];
        for (uint32_t x = static_cast<uint32_t>(x_begin); x < x_end; ++x) {
          const double *px = origin + static_cast<int64_t>(x + 1) * s0;
          for (uint32_t y = 0; y < g.ay; ++y) {
            const double *py = px + static_cast<int64_t>(y + 1) * s1;
            for (uint32_t z = 0; z < g.az; ++z) {
              const double *pz = py + static_cast<int64_t>(z + 1) * s2;
              for (uint32_t w = 0; w < g.aw; ++w) {
                const double *p = pz + static_cast<int64_t>(w + 1) * s3;
                const uint32_t q = static_cast<uint32_t>(p - origin);
                for (uint8_t k = 1; k < top; ++k) {
                  if (!listed[k])
                    continue;
                  const unsigned taken = up_k[k][q] | down_k[k][q];
                  if (taken + 1u == (1u << tb.types[k]))
                    continue;
                  for (uint8_t m = 0; m < tb.types[k]; ++m) {
                    if ((taken >> m) & 1u)
                      continue;
                    const double b = cells.birth(p, k, m);
                    if (b < threshold)
                      out.cells[k].emplace_back(b, x, y, z, w, m);
                  }
                }
                if (top_pairs && top_parents[q].load(std::memory_order_relaxed) == kOutside &&
                    cells.birth(p, top, 0) < threshold) {
                  top_parents[q].store(q, std::memory_order_relaxed);
                  out.tops.push_back(q);
                }
              }
            }
          }
        }
      });

  lap("critical cells");
  for (uint8_t k = 1; k < top; ++k) {
    if (!listed[k])
      continue;
    std::vector<std::vector<Cube> *> parts;
    size_t count = 0;
    for (Output &out : outputs) {
      parts.push_back(&out.cells[k]);
      count += out.cells[k].size();
    }
    sort_columns(parts, cubicalripser::worker_count(config.num_threads, count, size_t{1} << 14),
                 critical[k]);
  }
  lap("sort");
  up[1].release();
  down[1].release();
  // The reduction numbers the cells of one dimension in 31 bits.
  for (uint8_t k = 1; k < top; ++k) {
    if (critical[k].size() >= kTailFlag)
      return false;
  }

  critical_vertices.clear();
  critical_tops.clear();
  present = 0;
  const Output *least = nullptr;
  for (const Output &out : outputs) {
    critical_vertices.insert(critical_vertices.end(), out.critical_vertices.begin(),
                             out.critical_vertices.end());
    critical_tops.insert(critical_tops.end(), out.tops.begin(), out.tops.end());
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
  return true;
}

template <bool T> bool CriticalPairs::Impl::dimension0() {
  if (!scan<T>())
    return false;
  Lap lap(config.verbose);
  const Cells<T> cells(g, tb);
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
  const size_t vertex_count = critical_vertices.size();
  std::vector<uint32_t> end_a(edge_count), end_b(edge_count);
  std::vector<double> born(vertex_count);
  std::vector<uint32_t> up_(vertex_count);
  {
    std::atomic<uint32_t> *const hang = parent.get();
    const std::vector<uint32_t> &numbered = critical_vertices;
    auto number = [&numbered](uint32_t v) {
      return static_cast<uint32_t>(std::lower_bound(numbered.begin(), numbered.end(), v) -
                                   numbered.begin());
    };
    cubicalripser::parallel_blocks(
        edge_count, cubicalripser::worker_count(config.num_threads, edge_count, 4096),
        [&, hang](unsigned, size_t begin, size_t end) {
          for (size_t i = begin; i < end; ++i) {
            const uint32_t a = position(edges[i]);
            const uint32_t b = static_cast<uint32_t>(a + stride[edges[i].m()]);
            end_a[i] = number(fixed_root(hang, a));
            end_b[i] = number(fixed_root(hang, b));
          }
        });
    cubicalripser::parallel_blocks(
        vertex_count, cubicalripser::worker_count(config.num_threads, vertex_count, 4096),
        [&](unsigned, size_t begin, size_t end) {
          for (size_t v = begin; v < end; ++v) {
            born[v] = cells.birth(base + critical_vertices[v], 0, 0);
            up_[v] = static_cast<uint32_t>(v);
          }
        });
  }
  parent.reset();
  lap("ends of the critical edges");

  uint64_t merges = 0;
  for (size_t i = edge_count; i-- > 0;) { // increasing birth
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
    if (birth != death) {
      // The death is located at the end of the edge with the larger value,
      // the far end at a tie.
      const uint32_t a = position(e);
      const uint32_t b = static_cast<uint32_t>(a + stride[e.m()]);
      const uint32_t at = cells.birth(base + a, 0, 0) > cells.birth(base + b, 0, 0) ? a : b;
      const auto bv = voxel(critical_vertices[dying], birth);
      const auto dv = voxel(at, death);
      pairs.emplace_back(0, birth, death, bv[0], bv[1], bv[2], bv[3], dv[0],
                         dv[1], dv[2], dv[3]);
    }
    e.index = NONE; // the edge is not a column of dimension 1
  }

  // The components left never die.  joint_pairs.cpp reports a single one at
  // the root left by the first merge that involves a vertex of the least
  // value, and several by increasing packed index of their roots.
  auto essential = [&](uint32_t root) {
    const double birth = cells.birth(base + root, 0, 0);
    const auto bv = voxel(root, birth);
    pairs.emplace_back(0, birth, g.threshold, bv[0], bv[1], bv[2], bv[3],
                       NO_VOXEL, NO_VOXEL, NO_VOXEL, NO_VOXEL);
  };
  const uint64_t components = vertex_count - merges;
  if (components == 1) {
    essential(present > 1 ? first_root : critical_vertices[root_of(up_.data(), 0)]);
  } else if (components > 1) {
    std::vector<std::pair<uint64_t, uint32_t>> roots;
    roots.reserve(static_cast<size_t>(components));
    for (size_t v = 0; v < vertex_count; ++v) {
      if (up_[v] == v)
        roots.emplace_back(packed(critical_vertices[v]), critical_vertices[v]);
    }
    std::sort(roots.begin(), roots.end());
    for (const auto &root : roots)
      essential(root.second);
  }
  lap("union-find");
  std::vector<uint32_t>().swap(critical_vertices);

  columns.clear();
  if (config.maxdim > 0) {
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
  const Cells<T> cells(g, tb);
  const uint8_t top = tb.top;
  const uint8_t fd = static_cast<uint8_t>(top - 1);
  const std::vector<Cube> &cols = critical[fd];
  const size_t count = cols.size();
  top_pivot.assign(count, kNoCell);

  // As in dimension 0: only critical top cells and the outside are ever
  // roots.  They are numbered by their place in critical_tops, the outside
  // after them, and the two a facet joins are found on all threads.
  const uint32_t outside = static_cast<uint32_t>(critical_tops.size());
  std::vector<uint32_t> end0(count), end1(count), at(count);
  std::vector<double> born(outside);
  std::vector<uint64_t> index(outside);
  std::vector<uint32_t> up_(static_cast<size_t>(outside) + 1);
  {
    std::atomic<uint32_t> *const hang = top_parent.get();
    const std::vector<uint32_t> &numbered = critical_tops;
    cubicalripser::parallel_blocks(
        count, cubicalripser::worker_count(config.num_threads, count, 4096),
        [&, hang](unsigned, size_t begin, size_t end) {
          for (size_t i = begin; i < end; ++i) {
            const Cube &s = cols[i];
            const double *p = g.cell_ptr(s.x(), s.y(), s.z(), s.w());
            const Neighbor *c = tb.coface[fd][s.m()];
            uint32_t ends[2];
            for (int j = 0; j < 2; ++j) {
              // A top cell at or above the threshold, as one in the padding,
              // leads outside.
              const uint32_t r =
                  fixed_root(hang, static_cast<uint32_t>(p + c[j].delta - base));
              ends[j] = r == kOutside
                            ? outside
                            : static_cast<uint32_t>(
                                  std::lower_bound(numbered.begin(), numbered.end(), r) -
                                  numbered.begin());
            }
            end0[i] = ends[0];
            end1[i] = ends[1];
            at[i] = static_cast<uint32_t>(p - base);
          }
        });
    cubicalripser::parallel_blocks(
        outside, cubicalripser::worker_count(config.num_threads, outside, 4096),
        [&](unsigned, size_t begin, size_t end) {
          for (size_t t = begin; t < end; ++t) {
            born[t] = cells.birth(base + critical_tops[t], top, 0);
            index[t] = packed(critical_tops[t]);
            up_[t] = static_cast<uint32_t>(t);
          }
        });
    up_[outside] = outside;
  }
  top_parent.reset();
  lap("ends of the critical facets");

  uint8_t *const merging = up[fd].data();
  constexpr size_t kAhead = 16;
  for (size_t i = 0; i < count; ++i) { // decreasing birth
    if (i + kAhead < count)
      prefetch(merging + at[i + kAhead]);
    const uint32_t r[2] = {root_of(up_.data(), end0[i]), root_of(up_.data(), end1[i])};
    if (r[0] == r[1])
      continue;
    // The pivot is the root that comes first: the older one and, of two
    // born together, the one of larger packed index.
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
    top_pivot[i] = critical_tops[r[dying]];
    merging[at[i]] |= static_cast<uint8_t>(1u << cols[i].m());
  }
  std::vector<uint32_t>().swap(critical_tops);
  lap("top cells' union-find");
}

// The pairs of the top dimension, from the forest and the pivots of the
// dimension below.
template <bool T> void CriticalPairs::Impl::top_dimension() {
  build_forest<T>();
  Lap lap(config.verbose);
  const Cells<T> cells(g, tb);
  const uint8_t top = tb.top;
  const uint8_t fd = static_cast<uint8_t>(top - 1);
  const std::vector<Cube> &cols = critical[fd];
  if (config.verbose) {
    std::cout << "# critical cells: " << cols.size() << std::endl;
  }
  const unsigned workers =
      cubicalripser::worker_count(config.num_threads, cols.size(), 4096);
  std::vector<std::vector<WritePairs>> found(workers);
  cubicalripser::parallel_blocks(
      cols.size(), workers, [&](unsigned worker, size_t begin, size_t end) {
        std::vector<WritePairs> &out = found[worker];
        for (size_t i = begin; i < end; ++i) {
          const Cube &s = cols[i];
          if (top_pivot[i] != kNoCell) {
            const double death = cells.birth(base + top_pivot[i], top, 0);
            if (s.birth != death) {
              const auto c = coordinates(top_pivot[i]);
              const auto b = g.ParentVoxel(fd, s);
              const auto d = g.ParentVoxel(top, Cube(death, c[0], c[1], c[2], c[3], 0));
              out.emplace_back(fd, s.birth, death, b[0], b[1], b[2], b[3], d[0], d[1],
                               d[2], d[3]);
            }
          } else if (!owner || owner[i].load(std::memory_order_relaxed) == kNoCell) {
            // A zero column that the dimension below did not clear.
            const auto b = g.ParentVoxel(fd, s);
            out.emplace_back(fd, s.birth, g.threshold, b[0], b[1], b[2], b[3],
                             NO_VOXEL, NO_VOXEL, NO_VOXEL, NO_VOXEL);
          }
        }
      });
  for (const std::vector<WritePairs> &part : found)
    pairs.insert(pairs.end(), part.begin(), part.end());
  lap("pairs");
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
template <bool T> void CriticalPairs::Impl::reduce(uint8_t dim) {
  const Cells<T> cells(g, tb);
  Lap lap(config.verbose);
  const std::vector<Cube> &ctr = columns;
  const size_t ctl_size = ctr.size();
  const uint8_t rd = static_cast<uint8_t>(dim + 1); // the rows' dimension
  const std::vector<Cube> &rows = critical[rd];
  if (ctl_size >= kNoCell || rows.size() >= kTailFlag) {
    throw std::length_error("too many cells to reduce (at most 2^31 - 1 per dimension)");
  }
  const double threshold = g.threshold;
  const uint8_t *const row_up = up[rd].data();
  const uint8_t *const row_down = down[rd].data();
  const double *const origin = base;

  // The cofacets of a cell that can be pivots, in the order of the coface
  // table.
  auto coboundary = [&, row_up, origin](const Cube &cell, CachedColumn &out) {
    out.clear();
    const uint8_t m = cell.m();
    const double *p = g.cell_ptr(cell.x(), cell.y(), cell.z(), cell.w());
    const Neighbor *c = tb.coface[dim][m];
    const int count = tb.coface_count[dim][m];
    for (int i = 0; i < count; ++i) {
      const double *pc = p + c[i].delta;
      if ((row_up[pc - origin] >> c[i].type) & 1u)
        continue;
      const double b = cells.birth(pc, rd, c[i].type);
      if (b < threshold)
        out.emplace_back(b, cell.x() + static_cast<uint32_t>(c[i].off[0]),
                         cell.y() + static_cast<uint32_t>(c[i].off[1]),
                         cell.z() + static_cast<uint32_t>(c[i].off[2]),
                         cell.w() + static_cast<uint32_t>(c[i].off[3]), c[i].type);
    }
  };
  // True when the row is in an apparent pair with a facet.
  auto apparent = [&, row_down, origin](const Cube &row) {
    return ((row_down[g.cell_ptr(row.x(), row.y(), row.z(), row.w()) - origin] >>
             row.m()) & 1u) != 0u;
  };
  // That facet: the column that owns the row.
  auto owner_of = [&](const Cube &row) {
    const uint8_t m = row.m();
    double fb;
    const Neighbor &f = tb.facet[rd][m][cells.youngest_facet(
        g.cell_ptr(row.x(), row.y(), row.z(), row.w()), rd, m, fb)];
    return Cube(fb, row.x() + static_cast<uint32_t>(f.off[0]),
                row.y() + static_cast<uint32_t>(f.off[1]),
                row.z() + static_cast<uint32_t>(f.off[2]),
                row.w() + static_cast<uint32_t>(f.off[3]), f.type);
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

  // The numbers of the rows that can be pivots.
  const RankMap rank(rows, row_workers, [&, row_up](const Cube &c) {
    return ((row_up[position(c)] >> c.m()) & 1u) == 0u;
  });
  lap("rows");

  // A column at work on one thread: the rows over the critical cells in
  // `tree`, and in `lazy` the rows that were not looked at yet.
  struct Reducer {
    BitTree tree;
    LazyColumn lazy;
    bool lazy_active = false; // `lazy` may hold rows
    bool lazy_used = false;   // `lazy` has to be cleared
    WordArena arena;
    std::deque<CachedColumn> tails;
    CachedColumn batch, runs, runs_tmp;
    std::vector<size_t> run_ends, run_ends_tmp;
    std::vector<uint32_t> scratch;
    uint64_t replaced = 0, cells = 0, cut = 0, direct = 0, additions = 0, taken = 0;
  };
  std::vector<Reducer> reducers(workers);
  // The stored form of each column: the number of its rows (with kTailFlag
  // when rows follow that were not looked at), then the rows from the pivot
  // on, then for kTailFlag the address of those other rows in pivot order.
  // The first row of a stored column comes before all the rows it stands for.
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
        CubeQue heap;
        CachedColumn batch;
        std::vector<uint64_t> keys; // the critical rows of a chunk's columns
        std::vector<uint32_t> found;
        struct Pending {
          size_t end;
          const CachedColumn *tail;
        };
        std::vector<Pending> pending;
        uint64_t replaced = 0, cells_out = 0, cut = 0;
        auto pop = [&heap]() { // false when the row cancels
          const uint64_t index = heap.top().index;
          heap.pop();
          bool odd = true;
          while (!heap.empty() && heap.top().index == index) {
            heap.pop();
            odd = !odd;
          }
          return odd;
        };
        for (;;) {
          const size_t begin = next.fetch_add(kChunk);
          if (begin >= ctl_size)
            break;
          const size_t end = std::min(ctl_size, begin + kChunk);
          keys.clear();
          pending.clear();
          for (size_t i = begin; i < end; ++i) {
            heap.clear();
            coboundary(ctr[i], batch);
            for (const Cube &c : batch)
              heap.push(c);
            const size_t first = keys.size();
            const CachedColumn *tail = nullptr;
            uint32_t passed = 0;
            while (!heap.empty()) {
              const Cube lead = heap.top();
              if (!pop())
                continue;
              if (!apparent(lead)) {
                keys.push_back(lead.index);
                continue;
              }
              if (passed >= budget && keys.size() != first) {
                CachedColumn rest(1, lead);
                while (!heap.empty()) {
                  const Cube row = heap.top();
                  if (pop())
                    rest.push_back(row);
                }
                w.tails.push_back(std::move(rest));
                tail = &w.tails.back();
                ++cut;
                break;
              }
              ++passed;
              coboundary(owner_of(lead), batch);
              for (const Cube &c : batch) {
                if (c.index != lead.index)
                  heap.push(c);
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
              uint32_t *b = w.arena.allocate(1 + count + (pd.tail != nullptr ? kTailWords : 0));
              b[0] = count | (pd.tail != nullptr ? kTailFlag : 0u);
              std::copy(found.begin() + at, found.begin() + pd.end, b + 1);
              if (pd.tail != nullptr)
                std::memcpy(b + 1 + count, &pd.tail, sizeof(pd.tail));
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
      });
  lap("expand");

  std::atomic<uint32_t> *const owners = owner.get();
  next.store(0);
  constexpr size_t kReduceChunk = 128;
  cubicalripser::parallel_blocks(
      workers, workers, [&](unsigned worker, size_t, size_t) {
        Reducer &w = reducers[worker];
        w.tree.resize(rows.size());
        const CubeComparator earlier_column; // the later of two rows as pivots
        uint64_t direct = 0, additions = 0, taken = 0;

        auto add = [&w](const uint32_t *block) {
          const uint32_t count = block_size(block);
          for (uint32_t k = 1; k <= count; ++k)
            w.tree.toggle(block[k]);
          if (const CachedColumn *tail = block_tail(block)) {
            w.lazy.add_run(tail->data(), tail->data() + tail->size());
            w.lazy_active = w.lazy_used = true;
          }
        };
        // The pivot of the column at work, kNoCell when the column is zero.
        auto lead = [&]() -> uint32_t {
          for (;;) {
            const uint32_t r = w.tree.max();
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
              coboundary(owner_of(h), w.batch);
              w.lazy.add_fresh(w.batch); // h cancels
              continue;
            }
            const uint32_t rh = rank.find(h.index);
            if (r != kNoCell && rh < r) {
              w.lazy.unpop();
              return r;
            }
            w.lazy.drop();
            w.tree.toggle(rh);
          }
        };
        // Stores the column at work, whose pivot is known, and empties it.
        auto publish = [&]() -> const uint32_t * {
          std::vector<uint32_t> &ranks = w.scratch;
          ranks.clear();
          for (uint32_t r; (r = w.tree.max()) != kNoCell; w.tree.toggle(r))
            ranks.push_back(r);
          const CachedColumn *tail = nullptr;
          if (w.lazy_used) {
            if (w.lazy_active) {
              CachedColumn rest =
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
          uint32_t *block = w.arena.allocate(1 + count + (tail != nullptr ? kTailWords : 0));
          block[0] = count | (tail != nullptr ? kTailFlag : 0u);
          std::copy(ranks.begin(), ranks.end(), block + 1);
          if (tail != nullptr)
            std::memcpy(block + 1 + count, &tail, sizeof(tail));
          return block;
        };

        for (;;) {
          const size_t begin = next.fetch_add(kReduceChunk);
          if (begin >= ctl_size)
            break;
          const size_t end = std::min(ctl_size, begin + kReduceChunk);
          for (size_t i = begin; i < end; ++i) {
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
                add(stored[j].load());
                add(block);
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
                add(block);
                loaded = true;
              }
              add(other);
              added = true;
              ++additions;
            }
          }
        }
        w.direct = direct;
        w.additions = additions;
        w.taken = taken;
      });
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
  std::vector<std::vector<WritePairs>> found(workers);
  cubicalripser::parallel_blocks(
      ctl_size, workers, [&](unsigned worker, size_t begin, size_t end) {
        std::vector<WritePairs> &out = found[worker];
        for (size_t i = begin; i < end; ++i) {
          const Cube &s = ctr[i];
          if (low[i] == kNoCell) {
            if (s.birth != threshold) {
              const auto b = g.ParentVoxel(dim, s);
              out.emplace_back(dim, s.birth, threshold, b[0], b[1], b[2], b[3], NO_VOXEL,
                               NO_VOXEL, NO_VOXEL, NO_VOXEL);
            }
          } else {
            const Cube &t = rows[low[i]];
            if (s.birth != t.birth) {
              const auto b = g.ParentVoxel(dim, s);
              const auto d = g.ParentVoxel(rd, t);
              out.emplace_back(dim, s.birth, t.birth, b[0], b[1], b[2], b[3], d[0], d[1],
                               d[2], d[3]);
            }
          }
        }
      });
  for (const std::vector<WritePairs> &part : found)
    pairs.insert(pairs.end(), part.begin(), part.end());
  lap("pairs");
  up[rd].release();
  down[rd].release();
}

template <bool T> void CriticalPairs::Impl::dimension(uint8_t dim) {
  const uint8_t top = tb.top;
  if (dim + 1 == top) {
    top_dimension<T>();
    return;
  }
  if (dim > 1)
    assemble(dim);
  if (dim + 2 == top)
    build_forest<T>(); // its merging cells are rows this reduction drops
  reduce<T>(dim);
  std::vector<Cube>().swap(columns);
}

bool CriticalPairs::supports(const DenseCubicalGrids &dcg) {
  if (dcg.dim < 3 || dcg.config->periodic != 0 || dcg.config->representatives)
    return false;
  // Cells are numbered in 32 bits by their position in the padded array.
  const uint64_t padded = static_cast<uint64_t>(dcg.ax + 2) * (dcg.ay + 2) *
                          (dcg.az + 2) * (dcg.dim == 4 ? dcg.aw + 2 : 1);
  return padded < std::numeric_limits<uint32_t>::max();
}

CriticalPairs::CriticalPairs(DenseCubicalGrids &dcg, std::vector<WritePairs> &pairs)
    : impl(std::make_unique<Impl>(dcg, pairs)) {}

CriticalPairs::~CriticalPairs() = default;

bool CriticalPairs::dimension0() {
  return impl->config.tconstruction ? impl->dimension0<true>()
                                    : impl->dimension0<false>();
}

void CriticalPairs::dimension(uint8_t dim) {
  if (impl->config.tconstruction)
    impl->dimension<true>(dim);
  else
    impl->dimension<false>(dim);
}
