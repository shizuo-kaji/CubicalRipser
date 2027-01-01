/* SPDX-License-Identifier: LGPL-3.0-or-later
 * This file is part of CubicalRipser.
 * See LICENSE and COPYING in the project root for full license terms.
 */
/* Homology cycles for the classes of a grid.

The cells are ordered by birth, then by dimension, then by increasing packed
index.  Reducing the boundary matrix in this order, column by column, gives
the class born at a k-cell b the cycle

    b + (k-cells older than b that destroy a class).

There is only one such cycle, since the boundaries of the cells that destroy
a class are linearly independent, so it can be found without that reduction:

- k = 0: the vertex b.

- k = 1: the edges that destroy a class are those of the minimum spanning
  forest of the vertices and edges.  The cycle is b and the path between its
  ends in that forest (Primal).

- k = d - 1 on a grid with d axes: dually, the facets (cells of dimension
  d - 1) are the edges of a graph on the top cells, and those that create a
  class span a tree of it.  Without b, the tree falls into two parts, and the
  facets between them are the cycle.  Periodic axes add a few facets outside
  the tree that create a class (Dual).

- k = d with every axis periodic: all top cells.

- k = 2 on a 4D grid: the reduction, for the 2-cells alone (SquareReduction),
  skipping zero-length 2-cycle creators, projecting boundaries onto non-forest
  edges, and reconstructing requested cycles by dependency back-substitution.

The pairs of dimension 0 come from the forest, those of dimension d - 1 from
the tree, and those between from critical_pairs.cpp with the same order of
cells.
*/

#include "representatives.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif

#include "critical_pairs.h"
#include "cube.h"
#include "cubical_cells.h"
#include "dense_cubical_grids.h"
#include "interrupt.h"
#include "parallel.h"
#include "radix_sort.h"
#include "union_find.h"

namespace {

constexpr uint32_t kNoColumn = std::numeric_limits<uint32_t>::max();

inline unsigned highest_bit64(uint64_t x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  return 63u - static_cast<unsigned>(__builtin_clzll(x));
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_ARM64))
  unsigned long idx = 0;
  _BitScanReverse64(&idx, x);
  return static_cast<unsigned>(idx);
#else
  unsigned idx = 0;
  while (x >>= 1)
    ++idx;
  return idx;
#endif
}

// Hierarchical 64-ary bitset supporting O(1) toggle and O(1) maximum query.
class LocalBitTree {
public:
  void resize(size_t rows) {
    depth_ = 0;
    size_t words = std::max<size_t>(1, (rows + 63u) / 64u);
    for (;;) {
      level_[depth_++].assign(words, 0);
      if (words == 1u)
        break;
      words = (words + 63u) / 64u;
    }
  }

  void toggle(uint32_t row) noexcept {
    size_t at = row;
    for (int k = 0;; ++k) {
      uint64_t &word = level_[k][at >> 6];
      const uint64_t before = word;
      word = before ^ (uint64_t{1} << (at & 63u));
      if (k + 1 == depth_ || (before != 0 && word != 0))
        return;
      at >>= 6;
    }
  }

  uint32_t max() const noexcept {
    if (depth_ == 0 || level_[depth_ - 1][0] == 0)
      return kNoColumn;
    size_t at = 0;
    for (int k = depth_ - 1; k >= 0; --k)
      at = (at << 6) | highest_bit64(level_[k][at]);
    return static_cast<uint32_t>(at);
  }

  void clear_active() noexcept {
    for (uint32_t r; (r = max()) != kNoColumn;) {
      toggle(r);
    }
  }

private:
  std::vector<uint64_t> level_[6];
  int depth_ = 0;
};

// Bump allocator for immutable `uint32_t` slices (`[count, item_0, ...]`).
class LocalWordArena {
public:
  uint32_t *allocate(size_t words) {
    if (words > left_) {
      const size_t size = std::max(words, kChunkWords);
      std::unique_ptr<uint32_t[]> chunk(new uint32_t[size]);
      chunks_.push_back(std::move(chunk));
      cursor_ = chunks_.back().get();
      left_ = size;
    }
    uint32_t *const at = cursor_;
    cursor_ += words;
    left_ -= words;
    return at;
  }

private:
  static constexpr size_t kChunkWords = size_t{1} << 18;
  std::vector<std::unique_ptr<uint32_t[]>> chunks_;
  uint32_t *cursor_ = nullptr;
  size_t left_ = 0;
};

// The order of the cells of one dimension.
bool older(const Cube &a, const Cube &b) {
  return a.birth != b.birth ? a.birth < b.birth : a.index < b.index;
}

// The sum over F_2 of two ordered lists of cells.
void add_cells(std::vector<Cube> &sum, const std::vector<Cube> &addon) {
  std::vector<Cube> out;
  out.reserve(sum.size() + addon.size());
  std::set_symmetric_difference(sum.begin(), sum.end(), addon.begin(), addon.end(),
                                std::back_inserter(out), older);
  sum.swap(out);
}

// The cells of the grid, their faces, and a number for each anchor.
class Lattice {
public:
  // A 1D grid is a 2D one with a single row of vertices, or with two under
  // the T-construction.
  const uint8_t axes;
  uint8_t periodic;
  uint32_t length[4];
  uint32_t stride[4];
  uint32_t anchors; // the anchors are numbered from 0 in the order of the index
  const double threshold;

  explicit Lattice(const DenseCubicalGrids &grid)
      : axes(std::max<uint8_t>(grid.dim, 2)),
        periodic(static_cast<uint8_t>(grid.config->periodic & ((1u << grid.dim) - 1u))),
        length{grid.ax, grid.ay, grid.az, grid.aw},
        stride{1u, grid.ax, grid.ax * grid.ay, grid.ax * grid.ay * grid.az},
        anchors(0), threshold(grid.threshold),
        g(grid), four_d(grid.dim == 4) {
    const uint64_t n = static_cast<uint64_t>(length[0]) * length[1] * length[2] * length[3];
    // Vertices, edges and facets are numbered in 32 bits.
    if (n >= kNoColumn / 6)
      throw std::length_error("representatives: too many cells");
    anchors = static_cast<uint32_t>(n);
  }

  uint8_t types(uint8_t k) const { return cubical_cells::type_count(four_d, k); }
  uint8_t spans(uint8_t k, uint8_t m) const { return cubical_cells::axes_of(four_d, k, m); }
  uint8_t type(uint8_t k, uint8_t spanned) const {
    return cubical_cells::type_of(four_d, k, spanned);
  }
  bool is_periodic(int a) const { return ((periodic >> a) & 1) != 0; }

  double birth(const std::array<uint32_t, 4> &c, uint8_t k, uint8_t m) const {
    return g.getBirth(c[0], c[1], c[2], c[3], m, k);
  }
  Cube cell(const std::array<uint32_t, 4> &c, uint8_t k, uint8_t m) const {
    return Cube(birth(c, k, m), c[0], c[1], c[2], c[3], m);
  }
  static std::array<uint32_t, 4> anchor(const Cube &c) { return {c.x(), c.y(), c.z(), c.w()}; }

  uint32_t number(const std::array<uint32_t, 4> &c) const {
    return c[0] + length[0] * (c[1] + length[1] * (c[2] + length[2] * c[3]));
  }
  std::array<uint32_t, 4> anchor(uint32_t number) const {
    std::array<uint32_t, 4> c;
    for (int a = 0; a < 3; ++a) {
      c[a] = number % length[a];
      number /= length[a];
    }
    c[3] = number;
    return c;
  }

  // The coordinates around `at` on axis a, where there are any.
  uint32_t next(uint32_t at, int a) const { return at + 1 == length[a] ? 0 : at + 1; }
  uint32_t previous(uint32_t at, int a) const { return at == 0 ? length[a] - 1 : at - 1; }

  // Calls f for each facet of a k-cell.
  template <typename F> void each_facet(const Cube &c, uint8_t k, F &&f) const {
    const uint8_t s = spans(k, c.m());
    for (int a = 0; a < axes; ++a) {
      if (((s >> a) & 1) == 0)
        continue;
      const uint8_t m = type(static_cast<uint8_t>(k - 1), static_cast<uint8_t>(s & ~(1u << a)));
      std::array<uint32_t, 4> at = anchor(c);
      f(cell(at, static_cast<uint8_t>(k - 1), m));
      at[a] = next(at[a], a);
      f(cell(at, static_cast<uint8_t>(k - 1), m));
    }
  }
  // And for each cofacet.
  template <typename F> void each_cofacet(const Cube &c, uint8_t k, F &&f) const {
    const uint8_t s = spans(k, c.m());
    for (int a = 0; a < axes; ++a) {
      if (((s >> a) & 1) != 0)
        continue;
      const uint8_t m = type(static_cast<uint8_t>(k + 1), static_cast<uint8_t>(s | (1u << a)));
      std::array<uint32_t, 4> at = anchor(c);
      if (is_periodic(a) || at[a] + 1 != length[a])
        f(cell(at, static_cast<uint8_t>(k + 1), m));
      if (is_periodic(a) || at[a] != 0) {
        at[a] = previous(at[a], a);
        f(cell(at, static_cast<uint8_t>(k + 1), m));
      }
    }
  }

  // Calls f for each k-cell, also at or above the threshold, by increasing
  // index.
  template <typename F> void each_cell(uint8_t k, F &&f) const {
    for (uint8_t m = 0; m < types(k); ++m) {
      const uint8_t s = spans(k, m);
      uint32_t end[4]; // of the anchors: the cell needs a next coordinate
      for (int a = 0; a < 4; ++a)
        end[a] = length[a] - (((s >> a) & 1) != 0 && !is_periodic(a) ? 1 : 0);
      std::array<uint32_t, 4> c;
      for (c[3] = 0; c[3] < end[3]; ++c[3])
        for (c[2] = 0; c[2] < end[2]; ++c[2]) {
          cubicalripser::check_interrupt(g.config->interrupt);
          for (c[1] = 0; c[1] < end[1]; ++c[1])
            for (c[0] = 0; c[0] < end[0]; ++c[0])
              f(cell(c, k, m));
        }
    }
  }

  // The k-cells below the threshold, from the oldest to the youngest, and
  // optionally the others (`absent != nullptr`), enumerated and stably sorted
  // in parallel with byte-for-byte thread-count independence.
  void list(uint8_t k, std::vector<Cube> &present, std::vector<Cube> *absent,
            int num_threads) const {
    present.clear();
    if (absent != nullptr)
      absent->clear();
    cubicalripser::Interrupt *const interrupt = g.config->interrupt;

    struct TypeBox {
      uint8_t m;
      uint32_t end[4];
      size_t row_begin;
      size_t row_end;
    };
    std::array<TypeBox, cubical_cells::kMaxTypes> boxes{};
    size_t n_boxes = 0;
    size_t total_rows = 0;
    size_t total_cells = 0;
    for (uint8_t m = 0; m < types(k); ++m) {
      const uint8_t s = spans(k, m);
      uint32_t end[4];
      for (int a = 0; a < 4; ++a)
        end[a] = length[a] - (((s >> a) & 1) != 0 && !is_periodic(a) ? 1 : 0);
      const size_t rows_m =
          (end[0] == 0) ? 0
                        : static_cast<size_t>(end[1]) * end[2] * end[3];
      if (rows_m == 0)
        continue;
      boxes[n_boxes++] = {m, {end[0], end[1], end[2], end[3]}, total_rows, total_rows + rows_m};
      total_rows += rows_m;
      total_cells += rows_m * end[0];
    }
    if (total_cells == 0)
      return;

    const unsigned workers =
        cubicalripser::worker_count(num_threads, total_cells, size_t{1} << 15);
    uint64_t diff_bits = 0;
    bool have_first = false;
    uint64_t first_key = 0;

    if (workers <= 1 || total_rows < 2) {
      present.reserve(total_cells);
      each_cell(k, [&](const Cube &cube) {
        if (cube.birth < threshold) {
          const uint64_t key = cubicalripser::double_to_monotone_uint(cube.birth);
          if (!have_first) {
            first_key = key;
            have_first = true;
          } else {
            diff_bits |= key ^ first_key;
          }
          present.push_back(cube);
        } else if (absent != nullptr) {
          absent->push_back(cube);
        }
      });
    } else {
      const size_t blocks = std::min<size_t>(total_rows, static_cast<size_t>(workers) * 4u);
      std::vector<size_t> pres_off(blocks + 1, 0);
      std::vector<size_t> abs_off(absent != nullptr ? blocks + 1 : 0, 0);

      auto visit_block = [&](size_t b, auto &&on_cell) {
        const size_t r0 = total_rows * b / blocks;
        const size_t r1 = total_rows * (b + 1) / blocks;
        for (size_t bi = 0; bi < n_boxes; ++bi) {
          const TypeBox &bx = boxes[bi];
          const size_t lo = std::max(r0, bx.row_begin);
          const size_t hi = std::min(r1, bx.row_end);
          if (lo >= hi)
            continue;
          const size_t yz = static_cast<size_t>(bx.end[1]) * bx.end[2];
          for (size_t r = lo; r < hi; ++r) {
            if (((r - lo) & 0x3fu) == 0u)
              cubicalripser::check_interrupt(interrupt);
            const size_t local = r - bx.row_begin;
            std::array<uint32_t, 4> c{
                0u,
                static_cast<uint32_t>(local % bx.end[1]),
                static_cast<uint32_t>((local / bx.end[1]) % bx.end[2]),
                static_cast<uint32_t>(local / yz),
            };
            for (c[0] = 0; c[0] < bx.end[0]; ++c[0])
              on_cell(cell(c, k, bx.m));
          }
        }
      };

      cubicalripser::parallel_blocks(
          blocks, workers,
          [&](unsigned, size_t b_begin, size_t b_end) {
            for (size_t b = b_begin; b < b_end; ++b) {
              size_t p_cnt = 0, a_cnt = 0;
              visit_block(b, [&](const Cube &cube) {
                if (cube.birth < threshold)
                  ++p_cnt;
                else if (absent != nullptr)
                  ++a_cnt;
              });
              pres_off[b + 1] = p_cnt;
              if (absent != nullptr)
                abs_off[b + 1] = a_cnt;
            }
          },
          interrupt);

      for (size_t b = 0; b < blocks; ++b) {
        pres_off[b + 1] += pres_off[b];
        if (absent != nullptr)
          abs_off[b + 1] += abs_off[b];
      }
      present.resize(pres_off[blocks]);
      if (absent != nullptr)
        absent->resize(abs_off[blocks]);

      std::vector<uint64_t> block_first(blocks, 0);
      std::vector<uint64_t> block_diff(blocks, 0);
      std::vector<uint8_t> block_has(blocks, 0);
      Cube *const p_dst = present.data();
      Cube *const a_dst = absent != nullptr ? absent->data() : nullptr;

      cubicalripser::parallel_blocks(
          blocks, workers,
          [&](unsigned, size_t b_begin, size_t b_end) {
            for (size_t b = b_begin; b < b_end; ++b) {
              size_t p_at = pres_off[b];
              size_t a_at = absent != nullptr ? abs_off[b] : 0;
              uint64_t fk = 0, df = 0;
              bool has = false;
              visit_block(b, [&](const Cube &cube) {
                if (cube.birth < threshold) {
                  const uint64_t key = cubicalripser::double_to_monotone_uint(cube.birth);
                  if (!has) {
                    fk = key;
                    has = true;
                  } else {
                    df |= key ^ fk;
                  }
                  p_dst[p_at++] = cube;
                } else if (a_dst != nullptr) {
                  a_dst[a_at++] = cube;
                }
              });
              block_has[b] = has ? 1u : 0u;
              block_first[b] = fk;
              block_diff[b] = df;
            }
          },
          interrupt);

      for (size_t b = 0; b < blocks; ++b) {
        if (!block_has[b])
          continue;
        if (!have_first) {
          first_key = block_first[b];
          have_first = true;
        } else {
          diff_bits |= block_first[b] ^ first_key;
        }
        diff_bits |= block_diff[b];
      }
    }

    // The sort by birth keeps the canonical packed-index order under ties.
    if (present.size() < 4096) {
      std::sort(present.begin(), present.end(), older);
    } else if (diff_bits != 0) {
      constexpr unsigned kBits = 11;
      constexpr unsigned kBuckets = 1u << kBits;
      constexpr uint64_t kMask = kBuckets - 1u;
      const unsigned sort_workers =
          cubicalripser::worker_count(num_threads, present.size(), size_t{1} << 14);
      std::vector<Cube> buffer(present.size());
      std::vector<uint32_t> histogram;
      std::vector<Cube> *src = &present;
      std::vector<Cube> *dst = &buffer;
      for (unsigned shift = 0; shift < 64; shift += kBits) {
        if (((diff_bits >> shift) & kMask) == 0u)
          continue;
        const Cube *const s_ptr = src->data();
        Cube *const d_ptr = dst->data();
        const bool moved = cubicalripser::radix_pass(
            src->size(), kBuckets, sort_workers, histogram,
            [s_ptr, shift](size_t i) {
              return static_cast<unsigned>(
                  (cubicalripser::double_to_monotone_uint(s_ptr[i].birth) >> shift) & kMask);
            },
            [s_ptr, d_ptr](size_t i, uint32_t pos) {
              d_ptr[pos] = s_ptr[i];
            },
            interrupt);
        if (moved)
          std::swap(src, dst);
      }
      if (src != &present)
        present.swap(buffer);
    }
  }

private:
  const DenseCubicalGrids &g;
  const bool four_d;
};

// An edge of a graph: the nodes it joins, and a number of the caller's.
struct Link {
  uint32_t a, b, id;
};

// The trees of a graph without cycles, each hung from one of its nodes.
struct Forest {
  std::vector<uint32_t> parent; // itself at a root
  std::vector<uint32_t> link;   // the id of the edge to the parent
  std::vector<uint32_t> depth;
  std::vector<uint32_t> order;  // parents first

  Forest() = default;
  // `root` is one of the roots; nodes without edges are left out of `order`.
  Forest(uint32_t nodes, const std::vector<Link> &links, uint32_t root)
      : parent(nodes), link(nodes, 0), depth(nodes, 0) {
    std::vector<uint32_t> start(static_cast<size_t>(nodes) + 1, 0);
    for (const Link &l : links) {
      ++start[l.a];
      ++start[l.b];
    }
    uint32_t sum = 0;
    for (uint32_t &s : start) {
      sum += s;
      s = sum;
    }
    std::vector<uint32_t> at(2 * links.size()); // the links at each node
    for (uint32_t i = 0; i < links.size(); ++i) {
      at[--start[links[i].a]] = i;
      at[--start[links[i].b]] = i;
    }
    std::iota(parent.begin(), parent.end(), 0u);
    order.reserve(links.size() + 1);
    auto hang = [&](uint32_t top) {
      size_t next = order.size();
      order.push_back(top);
      for (; next < order.size(); ++next) {
        const uint32_t v = order[next];
        for (uint32_t i = start[v]; i < start[v + 1]; ++i) {
          const Link &l = links[at[i]];
          const uint32_t u = l.a == v ? l.b : l.a;
          if (u == parent[v])
            continue;
          parent[u] = v;
          link[u] = l.id;
          depth[u] = depth[v] + 1;
          order.push_back(u);
        }
      }
    };
    if (nodes != 0)
      hang(root);
    for (uint32_t v = 0; v < nodes; ++v) {
      if (parent[v] == v && v != root && start[v] != start[v + 1])
        hang(v);
    }
  }
};

// The vertices and edges: the classes of dimension 0, and the paths in the
// minimum spanning forest.
class Primal {
public:
  // `edges`, from the oldest to the youngest, must outlive `cycle_packed`.
  Primal(const Lattice &lattice, const std::vector<Cube> &edges,
         bool need_forest, std::vector<uint8_t> *in_forest_mask,
         int num_threads, cubicalripser::Interrupt *interrupt,
         std::vector<CellPair> &classes)
      : lat(lattice), edges(edges),
        forest(build(need_forest, in_forest_mask, num_threads, interrupt, classes)) {
    // `order` is not needed after `Forest` is hung.
    std::vector<uint32_t>().swap(forest.order);
  }

  void cycle_packed(const Cube &b, std::vector<uint32_t> &ranks_scratch,
                    std::vector<uint64_t> &spool) const {
    uint32_t u, v;
    ends(b, u, v);
    ranks_scratch.clear();
    while (u != v) {
      uint32_t &deeper = forest.depth[u] >= forest.depth[v] ? u : v;
      ranks_scratch.push_back(forest.link[deeper]);
      deeper = forest.parent[deeper];
    }
    std::sort(ranks_scratch.begin(), ranks_scratch.end());
    for (const uint32_t r : ranks_scratch)
      spool.push_back(edges[r].index);
    // Every edge on the MSF path between b's endpoints is strictly older than b.
    spool.push_back(b.index);
  }

private:
  const Lattice &lat;
  const std::vector<Cube> &edges;
  Forest forest;

  void ends(const Cube &edge, uint32_t &u, uint32_t &v) const {
    const std::array<uint32_t, 4> c = Lattice::anchor(edge);
    const uint8_t a = edge.m();
    u = lat.number(c);
    v = (c[a] + 1u == lat.length[a])
            ? (u - (lat.length[a] - 1u) * lat.stride[a])
            : (u + lat.stride[a]);
  }

  Forest build(bool need_forest, std::vector<uint8_t> *in_forest_mask,
               int num_threads, cubicalripser::Interrupt *interrupt,
               std::vector<CellPair> &classes) const {
    std::vector<double> v_birth(lat.anchors);
    const unsigned workers =
        cubicalripser::worker_count(num_threads, lat.anchors, size_t{1} << 15);
    cubicalripser::parallel_blocks(
        lat.anchors, workers,
        [&](unsigned, size_t begin, size_t end) {
          for (size_t v = begin; v < end; ++v)
            v_birth[v] = lat.birth(lat.anchor(static_cast<uint32_t>(v)), 0, 0);
        },
        interrupt);

    if (in_forest_mask != nullptr)
      in_forest_mask->assign(edges.size(), 0u);

    std::vector<uint32_t> up(lat.anchors);
    std::iota(up.begin(), up.end(), 0u);
    std::vector<Link> links;
    if (need_forest)
      links.reserve(lat.anchors);

    for (uint32_t i = 0; i < edges.size(); ++i) {
      if ((i & ((1u << 20) - 1u)) == 0u)
        cubicalripser::check_interrupt(interrupt);
      uint32_t u, v;
      ends(edges[i], u, v);
      // A root is the oldest vertex of its component.  For distinct anchors,
      // `ru < rv` matches `Cube::index` order identically.
      const uint32_t ru = uf_find(up, u), rv = uf_find(up, v);
      if (ru == rv)
        continue;
      const bool ru_older =
          v_birth[ru] != v_birth[rv] ? v_birth[ru] < v_birth[rv] : ru < rv;
      const uint32_t dying = ru_older ? rv : ru;
      up[dying] = dying == ru ? rv : ru;
      if (need_forest)
        links.push_back({u, v, i});
      if (in_forest_mask != nullptr)
        (*in_forest_mask)[i] = 1u;
      if (v_birth[dying] != edges[i].birth) {
        const auto anc = lat.anchor(dying);
        classes.push_back(
            {0, Cube(v_birth[dying], anc[0], anc[1], anc[2], anc[3], 0), edges[i]});
      }
    }
    for (uint32_t v = 0; v < lat.anchors; ++v) {
      if (up[v] == v && v_birth[v] < lat.threshold) {
        const auto anc = lat.anchor(v);
        classes.push_back(
            {0, Cube(v_birth[v], anc[0], anc[1], anc[2], anc[3], 0), Cube()});
      }
    }
    if (!need_forest)
      return Forest();
    return Forest(lat.anchors, links, 0);
  }
};

// The top cells, joined by the facets between them, and the outside of the
// grid as one more node.
//
// The facets are added from the youngest to the oldest, after those at or
// above the threshold.  A facet that joins two components creates a class.
// The sum of the top cells of one component has only facets in its boundary
// that are not added yet, so the class dies when the last cell of either
// component enters: with the older of the two youngest cells.  The outside
// and the cells at or above the threshold never enter, so the class never
// dies when both components have one.  These facets span a tree.
//
// A facet that closes a loop creates a class when the loop has a new winding,
// one that is not a sum of windings of the loops before.  With every axis
// periodic, bit a of the winding of a loop is the parity of its steps from
// one end of axis a to the other.  With one axis that is not periodic, there
// is one bit, the parity of the steps between the outside and the last top
// cells of that axis: a loop can enter the grid on one side and leave it on
// the other.  With more such axes there is no winding.
class Dual {
public:
  // Adds the classes to `classes`.  `cycles` prepares cycle_packed(), on
  // `workers` threads.
  Dual(const Lattice &lattice, const std::vector<Cube> &facets,
       const std::vector<Cube> &absent, bool cycles, unsigned workers,
       cubicalripser::Interrupt *interrupt, std::vector<CellPair> &classes)
      : lat(lattice), fd(static_cast<uint8_t>(lattice.axes - 1)), outside(lattice.anchors) {
    const uint8_t all = static_cast<uint8_t>((1u << lat.axes) - 1u);
    for (uint8_t a = 0; a < lat.axes; ++a) {
      facet_type[a] = lat.type(fd, static_cast<uint8_t>(all & ~(1u << a)));
      across[facet_type[a]] = a;
      open_axes += lat.is_periodic(a) ? 0 : 1;
    }
    std::vector<Link> links;
    sweep(facets, absent, cycles, workers, interrupt, classes, links);
    if (!cycles)
      return;
    // With every axis periodic, nothing joins the outside.
    tree = Forest(outside + 1, links, open_axes == 0 ? 0 : outside);
    std::vector<Link>().swap(links);
    number_subtrees();
    reach(workers);
    if (!windings.empty())
      find_winding_cycles(facets);
    std::vector<uint32_t>().swap(tree.order);
    std::vector<uint32_t>().swap(tree.parent);
    std::vector<uint32_t>().swap(tree.link);
  }

  void cycle_packed(const Cube &b, std::vector<Cube> &out,
                    std::vector<uint64_t> &spool) const {
    for (const Winding &w : windings) {
      if (w.facet.index == b.index) {
        for (const Cube &c : w.cycle)
          spool.push_back(c.index);
        return;
      }
    }
    out.clear();
    // b is in the tree: the facets around the part of it below b, and for
    // each that creates a class by its winding the cycle of that class.
    const Sides s = sides(Lattice::anchor(b), b.m());
    const uint32_t child = tree.depth[s.low] > tree.depth[s.high] ? s.low : s.high;
    const uint32_t begin = first[child], count = size[child], end = begin + count;
    auto around = [&](uint32_t from, uint32_t to) {
      for (uint32_t i = from; i < to; ++i) {
        each_side(node[i], [&](uint32_t other, const std::array<uint32_t, 4> &f, uint8_t m) {
          if (first[other] - begin >= count)
            out.push_back(lat.cell(f, fd, m));
        });
      }
    };
    const uint32_t b0 = (begin + kBlock - 1) / kBlock, b1 = end / kBlock;
    if (b0 >= b1) {
      around(begin, end);
    } else {
      around(begin, b0 * kBlock);
      around(b1 * kBlock, end);
      std::vector<uint32_t> visit;
      for (uint32_t l = b0 + leaves, r = b1 + leaves; l < r; l /= 2, r /= 2) {
        if (l % 2 == 1)
          visit.push_back(l++);
        if (r % 2 == 1)
          visit.push_back(--r);
      }
      while (!visit.empty()) {
        const uint32_t k = visit.back();
        visit.pop_back();
        if (lowest[k] >= begin && highest[k] < end)
          continue;
        if (k >= leaves) {
          around((k - leaves) * kBlock, (k - leaves + 1) * kBlock);
        } else {
          visit.push_back(2 * k);
          visit.push_back(2 * k + 1);
        }
      }
    }
    std::sort(out.begin(), out.end(), older);
    if (!windings.empty()) {
      std::vector<const Winding *> more;
      for (const Winding &w : windings) {
        if (std::binary_search(out.begin(), out.end(), w.facet, older))
          more.push_back(&w);
      }
      for (const Winding *w : more)
        add_cells(out, w->cycle);
    }
    for (const Cube &c : out)
      spool.push_back(c.index);
  }

private:
  // The two nodes a facet joins, and the winding of the step between them.
  struct Sides {
    uint32_t low, high;
    uint8_t step;
  };
  // A facet that creates a class by the winding of its loop with the tree.
  struct Winding {
    Cube facet;
    uint8_t winding;
    std::vector<Cube> cycle;
  };

  const Lattice &lat;
  const uint8_t fd; // the dimension of the facets
  const uint32_t outside;
  uint8_t across[cubical_cells::kMaxTypes]{}; // the axis a facet of each type does not span
  uint8_t facet_type[4]{};                    // and the type for each axis
  int open_axes = 0;                          // axes that are not periodic
  std::vector<Winding> windings;
  Forest tree; // hung from the outside; its links hold the windings of the steps
  // The nodes of the subtree at v are node[first[v]], ..., size[v] of them.
  std::vector<uint32_t> first, size, node;
  // The least and the greatest place in `node` of the neighbors of a block of
  // kBlock nodes, at leaves + its number, and of the two halves 2k and 2k + 1
  // at k.
  static constexpr uint32_t kBlock = 16;
  uint32_t leaves = 1;
  std::vector<uint32_t> lowest, highest;

  // Calls f(neighbor, anchor, type) for each facet of a top cell.
  template <typename F> void each_side(uint32_t v, F &&f) const {
    const std::array<uint32_t, 4> c = lat.anchor(v);
    for (uint8_t a = 0; a < lat.axes; ++a) {
      const uint8_t m = facet_type[a];
      const uint32_t ca = c[a];
      const uint32_t len_a = lat.length[a];
      const uint32_t st_a = lat.stride[a];
      const bool per_a = lat.is_periodic(a);
      const uint32_t low_nb =
          ca != 0u ? (v - st_a)
                   : (per_a ? (v + (len_a - 1u) * st_a) : outside);
      f(low_nb, c, m);
      std::array<uint32_t, 4> at = c;
      at[a] = (ca + 1u == len_a) ? 0u : (ca + 1u);
      const uint32_t high_nb =
          per_a ? ((ca + 1u != len_a) ? (v + st_a) : (v - (len_a - 1u) * st_a))
                : ((ca + 2u < len_a) ? (v + st_a) : outside);
      f(high_nb, at, m);
    }
  }

  void reach(unsigned workers) {
    const uint32_t count = static_cast<uint32_t>(node.size());
    const uint32_t blocks = count / kBlock;
    while (leaves < blocks)
      leaves *= 2;
    lowest.assign(2 * static_cast<size_t>(leaves), kNoColumn);
    highest.assign(2 * static_cast<size_t>(leaves), 0);
    cubicalripser::parallel_blocks(blocks, workers, [&](unsigned, size_t begin, size_t end) {
      for (size_t b = begin; b < end; ++b) {
        uint32_t low = kNoColumn, high = 0;
        for (size_t i = b * kBlock; i < (b + 1) * kBlock; ++i) {
          if (node[i] == outside)
            continue;
          each_side(node[i], [&](uint32_t other, const std::array<uint32_t, 4> &, uint8_t) {
            low = std::min(low, first[other]);
            high = std::max(high, first[other]);
          });
        }
        lowest[leaves + b] = low;
        highest[leaves + b] = high;
      }
    });
    for (uint32_t k = leaves; k-- > 1;) {
      lowest[k] = std::min(lowest[2 * k], lowest[2 * k + 1]);
      highest[k] = std::max(highest[2 * k], highest[2 * k + 1]);
    }
  }

  Sides sides(const std::array<uint32_t, 4> &facet, uint8_t m) const {
    const uint8_t a = across[m];
    const uint32_t at = facet[a];
    const uint32_t base = lat.number(facet);
    const uint32_t st_a = lat.stride[a];
    const uint32_t len_a = lat.length[a];
    Sides s{outside, outside, 0};
    if (lat.is_periodic(a)) {
      s.high = base;
      s.low = (at == 0u) ? (base + (len_a - 1u) * st_a) : (base - st_a);
      s.step = static_cast<uint8_t>(open_axes == 0 && at == 0u ? 1u << a : 0u);
    } else {
      if (at + 1u != len_a)
        s.high = base;
      else
        s.step = open_axes == 1 ? 1 : 0;
      if (at != 0u)
        s.low = base - st_a;
    }
    return s;
  }

  void sweep(const std::vector<Cube> &facets, const std::vector<Cube> &absent,
             bool need_links, unsigned workers,
             cubicalripser::Interrupt *interrupt,
             std::vector<CellPair> &classes, std::vector<Link> &links) {
    constexpr double kInf = std::numeric_limits<double>::infinity();
    const uint32_t nodes = outside + 1;
    std::vector<double> top_birth(nodes, kInf);
    uint32_t end[4];
    for (int a = 0; a < 4; ++a)
      end[a] = lat.length[a] - (a < lat.axes && !lat.is_periodic(a) ? 1u : 0u);
    const size_t top_rows =
        (end[0] == 0u) ? 0u : static_cast<size_t>(end[1]) * end[2] * end[3];
    if (top_rows > 0u) {
      const unsigned t_workers =
          cubicalripser::worker_count(static_cast<int>(workers), top_rows * end[0], size_t{1} << 15);
      const size_t yz = static_cast<size_t>(end[1]) * end[2];
      cubicalripser::parallel_blocks(
          top_rows, t_workers,
          [&](unsigned, size_t r0, size_t r1) {
            for (size_t r = r0; r < r1; ++r) {
              if (((r - r0) & 0x3fu) == 0u)
                cubicalripser::check_interrupt(interrupt);
              std::array<uint32_t, 4> c{
                  0u,
                  static_cast<uint32_t>(r % end[1]),
                  static_cast<uint32_t>((r / end[1]) % end[2]),
                  static_cast<uint32_t>(r / yz),
              };
              const uint32_t row_base = lat.number(c);
              for (c[0] = 0; c[0] < end[0]; ++c[0]) {
                const double b = lat.birth(c, lat.axes, 0);
                if (b < lat.threshold)
                  top_birth[row_base + c[0]] = b;
              }
            }
          },
          interrupt);
    }
    std::vector<uint32_t> up(nodes);
    std::iota(up.begin(), up.end(), 0u);
    const bool winds = open_axes < 2;
    std::vector<uint8_t> parity(winds ? nodes : 0, 0);
    const int bits = open_axes == 0 ? lat.axes : 1;
    uint8_t basis[4] = {0, 0, 0, 0};
    if (need_links)
      links.reserve(outside);
    auto add = [&](const Cube &f, bool present) {
      const Sides s = sides(Lattice::anchor(f), f.m());
      uint32_t r0, r1;
      uint8_t step = 0;
      if (winds) {
        uint8_t p0 = 0, p1 = 0;
        r0 = uf_find_parity(up, parity, s.low, p0);
        r1 = uf_find_parity(up, parity, s.high, p1);
        step = static_cast<uint8_t>(p0 ^ p1 ^ s.step);
      } else {
        r0 = uf_find(up, s.low);
        r1 = uf_find(up, s.high);
      }
      if (r0 == r1) {
        if (winds && add_to_basis(basis, bits, step)) {
          windings.push_back({f, step, {}});
          if (present)
            classes.push_back({fd, f, Cube()});
        }
        return;
      }
      const bool ends0 = top_birth[r0] != kInf, ends1 = top_birth[r1] != kInf;
      const uint32_t dying =
          ends0 != ends1
              ? (ends0 ? r0 : r1)
              : ((top_birth[r0] != top_birth[r1] ? top_birth[r0] < top_birth[r1] : r0 < r1)
                     ? r0
                     : r1);
      up[dying] = dying == r0 ? r1 : r0;
      if (winds)
        parity[dying] = step;
      if (need_links)
        links.push_back({s.low, s.high, s.step});
      if (!present)
        return;
      if (!ends0 && !ends1) {
        classes.push_back({fd, f, Cube()});
      } else if (top_birth[dying] != f.birth) {
        const auto anc = lat.anchor(dying);
        classes.push_back(
            {fd, f, Cube(top_birth[dying], anc[0], anc[1], anc[2], anc[3], 0)});
      }
    };
    for (const Cube &f : absent)
      add(f, false);
    for (size_t i = facets.size(); i-- > 0;) {
      if ((i & ((1u << 20) - 1u)) == 0u)
        cubicalripser::check_interrupt(interrupt);
      add(facets[i], true);
    }
  }

  void number_subtrees() {
    const uint32_t nodes = outside + 1;
    size.assign(nodes, 1);
    for (size_t i = tree.order.size(); i-- > 1;)
      size[tree.parent[tree.order[i]]] += size[tree.order[i]];
    first.assign(nodes, 0);
    node.resize(tree.order.size());
    std::vector<uint32_t> free(nodes, 0); // where the next subtree in v's goes
    for (const uint32_t v : tree.order) {
      const uint32_t p = tree.parent[v];
      if (p != v) {
        first[v] = free[p];
        free[p] += size[v];
      }
      free[v] = first[v] + 1;
      node[first[v]] = v;
    }
  }

  // The winding of every loop is a sum of `windings`.  The cycle of the i-th
  // consists of the facets for which the loop they close with the tree has
  // the i-th winding in its sum.  It is a cycle, as the loop around a cell of
  // dimension d - 2 has winding 0 and is the sum of those of its facets; it
  // has no facet of the tree and none of the others in `windings`.
  void find_winding_cycles(const std::vector<Cube> &facets) {
    std::vector<uint8_t> to_root(static_cast<size_t>(outside) + 1, 0);
    for (const uint32_t v : tree.order) {
      if (tree.parent[v] != v)
        to_root[v] = static_cast<uint8_t>(to_root[tree.parent[v]] ^ tree.link[v]);
    }
    uint8_t terms[16] = {}; // of each winding, as bits
    for (unsigned t = 0; t < (1u << windings.size()); ++t) {
      uint8_t sum = 0;
      for (size_t i = 0; i < windings.size(); ++i) {
        if (((t >> i) & 1) != 0)
          sum ^= windings[i].winding;
      }
      terms[sum] = static_cast<uint8_t>(t);
    }
    for (const Cube &f : facets) {
      const Sides s = sides(Lattice::anchor(f), f.m());
      const uint8_t t = terms[to_root[s.low] ^ to_root[s.high] ^ s.step];
      for (size_t i = 0; i < windings.size(); ++i) {
        if (((t >> i) & 1) != 0)
          windings[i].cycle.push_back(f);
      }
    }
  }
};

// The cycles of dimension 2 on a 4D grid, by reducing only the destroying
// 2-cells and requested H_2 creators over non-forest 1-cells, then
// reconstructing requested chains by dependency back-substitution.
class SquareReduction {
public:
  SquareReduction(const Lattice &lat, const std::vector<Cube> &edges,
                  const std::vector<uint8_t> &in_forest,
                  const std::vector<CellPair> &classes,
                  const std::vector<Cube> &creators_dim2,
                  int num_threads, cubicalripser::Interrupt *interrupt) {
    std::vector<uint32_t> wanted_list;
    for (const CellPair &c : classes) {
      if (c.dim == 2)
        wanted_list.push_back(0u);
    }
    if (wanted_list.empty())
      return;
    wanted_list.clear();

    std::vector<Cube> squares;
    lat.list(2, squares, nullptr, num_threads);

    auto place = [&squares](const Cube &square) -> uint32_t {
      const auto it = std::lower_bound(squares.begin(), squares.end(), square, older);
      if (it == squares.end() || it->index != square.index)
        throw std::runtime_error("representatives: missing 2-cell in filtration list");
      return static_cast<uint32_t>(it - squares.begin());
    };

    // kind: 0 = destroyer candidate, 1 = wanted creator, 2 = unwanted creator.
    std::vector<uint8_t> kind(squares.size(), 0u);
    for (const Cube &c : creators_dim2)
      kind[place(c)] = 2u;
    for (const CellPair &c : classes) {
      if (c.dim != 2)
        continue;
      const uint32_t idx = place(c.creator);
      if (kind[idx] != 1u) {
        kind[idx] = 1u;
        const uint32_t slot = static_cast<uint32_t>(wanted_list.size());
        wanted_list.push_back(idx);
        creator_to_slot_.emplace(c.creator.index, slot);
      }
    }

    const unsigned workers =
        cubicalripser::worker_count(num_threads, squares.size(), size_t{1} << 14);
    cubicalripser::parallel_blocks(
        squares.size(), workers,
        [&](unsigned, size_t begin, size_t end) {
          for (size_t i = begin; i < end; ++i) {
            if (((i - begin) & 0x3fffu) == 0u)
              cubicalripser::check_interrupt(interrupt);
            if (kind[i] == 0u && creates_class_of_no_length(lat, squares[i]))
              kind[i] = 2u;
          }
        },
        interrupt);

    // Project 2-cell boundaries onto non-forest edges: forest edges remain kNoColumn.
    std::vector<uint32_t> edge_rank(static_cast<size_t>(lat.anchors) * lat.types(1), kNoColumn);
    for (uint32_t i = 0; i < edges.size(); ++i) {
      if (!in_forest[i]) {
        const size_t sl =
            static_cast<size_t>(lat.anchors) * edges[i].m() +
            lat.number(Lattice::anchor(edges[i]));
        edge_rank[sl] = i;
      }
    }

    struct SquareAxes {
      int a0, a1;
      size_t off0, off1;
    };
    std::array<SquareAxes, 6> sq_axes{};
    for (uint8_t m = 0; m < lat.types(2); ++m) {
      const uint8_t s = lat.spans(2, m);
      int found[2] = {0, 0}, cnt = 0;
      for (int a = 0; a < 4; ++a) {
        if ((s >> a) & 1)
          found[cnt++] = a;
      }
      const uint8_t em0 = lat.type(1, static_cast<uint8_t>(s & ~(1u << found[0])));
      const uint8_t em1 = lat.type(1, static_cast<uint8_t>(s & ~(1u << found[1])));
      sq_axes[m] = {found[0], found[1],
                    static_cast<size_t>(lat.anchors) * em0,
                    static_cast<size_t>(lat.anchors) * em1};
    }

    auto nonforest_boundary = [&](uint32_t sq_idx, uint32_t (&out_edges)[4]) -> unsigned {
      const Cube &c = squares[sq_idx];
      const SquareAxes &sa = sq_axes[c.m()];
      const std::array<uint32_t, 4> anc = Lattice::anchor(c);
      const uint32_t base_num = lat.number(anc);
      std::array<uint32_t, 4> far0 = anc;
      far0[sa.a0] = lat.next(far0[sa.a0], sa.a0);
      std::array<uint32_t, 4> far1 = anc;
      far1[sa.a1] = lat.next(far1[sa.a1], sa.a1);
      const uint32_t cand[4] = {
          edge_rank[sa.off0 + base_num],
          edge_rank[sa.off0 + lat.number(far0)],
          edge_rank[sa.off1 + base_num],
          edge_rank[sa.off1 + lat.number(far1)],
      };
      unsigned n = 0;
      for (uint32_t r : cand) {
        if (r == kNoColumn)
          continue;
        bool canceled = false;
        for (unsigned j = 0; j < n; ++j) {
          if (out_edges[j] == r) {
            out_edges[j] = out_edges[--n];
            canceled = true;
            break;
          }
        }
        if (!canceled)
          out_edges[n++] = r;
      }
      return n;
    };

    std::vector<uint32_t> owner(edges.size(), kNoColumn);
    std::vector<const uint32_t *> reduced_col(squares.size(), nullptr);
    std::vector<const uint32_t *> deps_of(squares.size(), nullptr);
    LocalWordArena arena;
    LocalBitTree col_tree;
    col_tree.resize(edges.size());
    std::vector<uint32_t> deps, col_scratch;

    for (uint32_t i = 0; i < squares.size(); ++i) {
      if ((i & 0xffu) == 0u)
        cubicalripser::check_interrupt(interrupt);
      if (kind[i] != 0u)
        continue;
      uint32_t b_edges[4];
      const unsigned nb = nonforest_boundary(i, b_edges);
      if (nb == 0u)
        continue;
      uint32_t max_e = b_edges[0];
      for (unsigned k = 1; k < nb; ++k)
        max_e = std::max(max_e, b_edges[k]);
      if (owner[max_e] == kNoColumn) {
        owner[max_e] = i;
        continue;
      }

      for (unsigned k = 0; k < nb; ++k)
        col_tree.toggle(b_edges[k]);
      deps.clear();
      uint32_t p = kNoColumn;
      while ((p = col_tree.max()) != kNoColumn && owner[p] != kNoColumn) {
        const uint32_t j = owner[p];
        deps.push_back(j);
        if (const uint32_t *rc = reduced_col[j]) {
          const uint32_t len = rc[0];
          for (uint32_t k = 1; k <= len; ++k)
            col_tree.toggle(rc[k]);
        } else {
          uint32_t jb[4];
          const unsigned jn = nonforest_boundary(j, jb);
          for (unsigned k = 0; k < jn; ++k)
            col_tree.toggle(jb[k]);
        }
      }
      if (p != kNoColumn) {
        owner[p] = i;
        col_scratch.clear();
        for (uint32_t r; (r = col_tree.max()) != kNoColumn;) {
          col_tree.toggle(r);
          col_scratch.push_back(r);
        }
        uint32_t *rc_buf = arena.allocate(1u + col_scratch.size());
        rc_buf[0] = static_cast<uint32_t>(col_scratch.size());
        std::copy(col_scratch.begin(), col_scratch.end(), rc_buf + 1);
        reduced_col[i] = rc_buf;

        uint32_t *dp_buf = arena.allocate(1u + deps.size());
        dp_buf[0] = static_cast<uint32_t>(deps.size());
        std::copy(deps.begin(), deps.end(), dp_buf + 1);
        deps_of[i] = dp_buf;
      }
    }

    // Reconstruct all wanted H_2 cycles in parallel via read-only reduction +
    // dependency back-substitution.
    const unsigned w_workers =
        cubicalripser::worker_count(num_threads, wanted_list.size(), 16);
    struct SliceRef {
      unsigned worker;
      size_t start;
      size_t len;
    };
    std::vector<SliceRef> slices(wanted_list.size());
    std::vector<std::vector<uint64_t>> worker_spools(w_workers);
    std::atomic<size_t> next_wanted{0};

    cubicalripser::parallel_blocks(
        w_workers, w_workers,
        [&](unsigned worker, size_t, size_t) {
          std::vector<uint64_t> local_spool;
          LocalBitTree w_col;
          LocalBitTree w_chain;
          w_col.resize(edges.size());
          w_chain.resize(squares.size());

          for (;;) {
            cubicalripser::check_interrupt(interrupt);
            const size_t begin = next_wanted.fetch_add(8);
            if (begin >= wanted_list.size())
              break;
            const size_t end = std::min(wanted_list.size(), begin + 8);
            for (size_t wi = begin; wi < end; ++wi) {
              const uint32_t b_sq = wanted_list[wi];
              uint32_t b_edges[4];
              const unsigned nb = nonforest_boundary(b_sq, b_edges);
              for (unsigned k = 0; k < nb; ++k)
                w_col.toggle(b_edges[k]);
              w_chain.toggle(b_sq);

              for (uint32_t p; (p = w_col.max()) != kNoColumn;) {
                const uint32_t j = owner[p];
                if (j == kNoColumn || j >= b_sq) {
                  w_col.clear_active();
                  w_chain.clear_active();
                  throw std::runtime_error(
                      "representatives: wanted 2-cell boundary did not reduce to zero");
                }
                w_chain.toggle(j);
                if (const uint32_t *rc = reduced_col[j]) {
                  const uint32_t len = rc[0];
                  for (uint32_t k = 1; k <= len; ++k)
                    w_col.toggle(rc[k]);
                } else {
                  uint32_t jb[4];
                  const unsigned jn = nonforest_boundary(j, jb);
                  for (unsigned k = 0; k < jn; ++k)
                    w_col.toggle(jb[k]);
                }
              }

              const size_t s0 = local_spool.size();
              for (uint32_t m; (m = w_chain.max()) != kNoColumn;) {
                w_chain.toggle(m);
                local_spool.push_back(squares[m].index);
                if (const uint32_t *dp = deps_of[m]) {
                  const uint32_t dlen = dp[0];
                  for (uint32_t k = 1; k <= dlen; ++k)
                    w_chain.toggle(dp[k]);
                }
              }
              std::reverse(local_spool.begin() + static_cast<std::ptrdiff_t>(s0),
                           local_spool.end());
              slices[wi] = {worker, s0, local_spool.size() - s0};
            }
          }
          worker_spools[worker] = std::move(local_spool);
        },
        interrupt);

    offsets_.resize(wanted_list.size() + 1, 0);
    for (size_t wi = 0; wi < wanted_list.size(); ++wi)
      offsets_[wi + 1] = offsets_[wi] + slices[wi].len;
    packed_cells_.resize(offsets_.back());
    for (size_t wi = 0; wi < wanted_list.size(); ++wi) {
      const SliceRef &sr = slices[wi];
      const uint64_t *src = worker_spools[sr.worker].data() + sr.start;
      std::copy(src, src + sr.len, packed_cells_.data() + offsets_[wi]);
    }
  }

  void append_packed(const Cube &b, std::vector<uint64_t> &spool) const {
    const auto it = creator_to_slot_.find(b.index);
    if (it == creator_to_slot_.end()) {
      spool.push_back(b.index);
      return;
    }
    const size_t s0 = offsets_[it->second];
    const size_t s1 = offsets_[it->second + 1];
    spool.insert(spool.end(), packed_cells_.begin() + static_cast<std::ptrdiff_t>(s0),
                 packed_cells_.begin() + static_cast<std::ptrdiff_t>(s1));
  }

private:
  std::unordered_map<uint64_t, uint32_t> creator_to_slot_;
  std::vector<size_t> offsets_;
  std::vector<uint64_t> packed_cells_;

  static bool creates_class_of_no_length(const Lattice &lat, const Cube &square) {
    Cube cofacet;
    lat.each_cofacet(square, 2, [&](const Cube &c) {
      if (cofacet.index == NONE || older(c, cofacet))
        cofacet = c;
    });
    if (cofacet.index == NONE || cofacet.birth != square.birth)
      return false;
    bool youngest = true;
    lat.each_facet(cofacet, 3, [&](const Cube &f) { youngest &= !older(square, f); });
    return youngest;
  }
};

struct RepresentativeKey {
  uint8_t dim;
  uint64_t birth;
  uint64_t death;

  bool operator==(const RepresentativeKey &other) const noexcept {
    return dim == other.dim && birth == other.birth && death == other.death;
  }
};

struct RepresentativeKeyHash {
  static uint64_t splitmix64(uint64_t z) noexcept {
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31U);
  }

  size_t operator()(const RepresentativeKey &key) const noexcept {
    const uint64_t h0 = splitmix64(key.birth);
    const uint64_t h1 = splitmix64(key.death ^ 0xd1b54a32d192ed03ULL);
    return static_cast<size_t>(
        splitmix64(h0 ^ (h1 << 1U) ^ (h1 >> 63U) ^ static_cast<uint64_t>(key.dim)));
  }
};

inline uint64_t double_bits(double value) noexcept {
  uint64_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

// Match each row of `pairs` to a class index in `classes` using the exact
// bitwise endpoints first, and on signed-zero mismatch the earliest remaining
// class equal in value (`-0.0 == +0.0`).
std::vector<uint32_t> match_classes_to_pairs(const std::vector<CellPair> &classes,
                                             const std::vector<WritePairs> &pairs,
                                             double threshold,
                                             cubicalripser::Interrupt *interrupt) {
  static constexpr uint32_t kNoClass = std::numeric_limits<uint32_t>::max();
  if (classes.size() >= kNoClass)
    throw std::length_error("representatives: too many classes");

  std::unordered_map<RepresentativeKey, uint32_t, RepresentativeKeyHash> head;
  head.reserve(classes.size());
  std::vector<uint32_t> next_cls(classes.size(), kNoClass);

  for (size_t i = classes.size(); i-- > 0;) {
    if ((i & 0xfffu) == 0u)
      cubicalripser::check_interrupt(interrupt);
    const CellPair &c = classes[i];
    const double death = c.destroyer.index != NONE ? c.destroyer.birth : threshold;
    const RepresentativeKey key{c.dim, double_bits(c.creator.birth), double_bits(death)};
    const uint32_t idx = static_cast<uint32_t>(i);
    auto [it, inserted] = head.emplace(key, idx);
    if (!inserted) {
      next_cls[idx] = it->second;
      it->second = idx;
    }
  }

  std::vector<uint32_t> matched(pairs.size(), kNoClass);
  constexpr uint64_t kSignBit = uint64_t{1} << 63;

  for (size_t r = 0; r < pairs.size(); ++r) {
    if ((r & 0xfffu) == 0u)
      cubicalripser::check_interrupt(interrupt);
    const WritePairs &p = pairs[r];
    const uint64_t b_bits = double_bits(p.birth);
    const uint64_t d_bits = double_bits(p.death);
    auto found = head.find({p.dim, b_bits, d_bits});
    if (found != head.end() && found->second != kNoClass) {
      const uint32_t idx = found->second;
      found->second = next_cls[idx];
      matched[r] = idx;
      continue;
    }

    if (p.birth == 0.0 || p.death == 0.0) {
      auto best_it = head.end();
      uint32_t best_idx = kNoClass;
      for (int fb = 0; fb <= (p.birth == 0.0 ? 1 : 0); ++fb) {
        for (int fd = 0; fd <= (p.death == 0.0 ? 1 : 0); ++fd) {
          if (fb == 0 && fd == 0)
            continue;
          const uint64_t alt_b = fb ? (b_bits ^ kSignBit) : b_bits;
          const uint64_t alt_d = fd ? (d_bits ^ kSignBit) : d_bits;
          auto it = head.find({p.dim, alt_b, alt_d});
          if (it != head.end() && it->second < best_idx) {
            best_idx = it->second;
            best_it = it;
          }
        }
      }
      if (best_idx != kNoClass) {
        best_it->second = next_cls[best_idx];
        matched[r] = best_idx;
        continue;
      }
    }

    throw std::runtime_error(
        "representatives: direct homology reduction did not reproduce a persistence interval");
  }
  return matched;
}

} // namespace

PackedRepresentativeCycles
compute_packed_representatives(DenseCubicalGrids *dcg, const Config &config,
                               const std::vector<WritePairs> &pairs,
                               bool want_int32_table) {
  if (dcg == nullptr)
    throw std::invalid_argument("representatives: missing cubical grid");
  const size_t cols = (dcg->dim == 4) ? 5u : 4u;
  const size_t rows = pairs.size();
  if (rows == 0u) {
    dcg->release_values();
    PackedRepresentativeCycles empty;
    empty.cols = cols;
    empty.offsets.assign(1, 0u);
    return empty;
  }

  const int maxdim =
      std::min<int>(std::max(0, config.maxdim), dcg->max_homology_dim());
  const double threshold = dcg->threshold;
  const bool four_d = (dcg->dim == 4);

  struct SpoolSlice {
    unsigned worker;
    size_t start;
    size_t len;
  };
  std::vector<SpoolSlice> row_slices(rows);
  std::vector<std::vector<uint64_t>> worker_spools;

  {
    const Lattice lat(*dcg);
    const int d = lat.axes;

    std::vector<CellPair> classes;
    std::vector<Cube> edges, absent;
    const bool need_edge_absent = (d == 2 && maxdim >= 1);
    const bool need_in_forest = (d == 4 && maxdim >= 2);
    std::vector<uint8_t> in_forest;

    lat.list(1, edges, need_edge_absent ? &absent : nullptr, config.num_threads);
    const Primal primal(lat, edges, maxdim >= 1,
                        need_in_forest ? &in_forest : nullptr,
                        config.num_threads, config.interrupt, classes);

    std::unique_ptr<const Dual> dual;
    std::unique_ptr<const SquareReduction> between;
    if (d > 2 && maxdim >= 1) {
      const uint8_t last = static_cast<uint8_t>(std::min(maxdim, d - 2));
      bool done = CriticalPairs::supports(*dcg);
      std::vector<Cube> creators_dim2;
      if (done) {
        CriticalPairs critical(*dcg, classes, last,
                               need_in_forest ? &creators_dim2 : nullptr);
        done = critical.dimension0();
        for (uint8_t k = 1; done && k <= last; ++k)
          critical.dimension(k);
      }
      if (!done)
        throw std::length_error("representatives: too many cells");
      if (need_in_forest) {
        between = std::make_unique<SquareReduction>(
            lat, edges, in_forest, classes, creators_dim2,
            config.num_threads, config.interrupt);
        std::vector<Cube>().swap(creators_dim2);
        std::vector<uint8_t>().swap(in_forest);
      }
    }
    if (maxdim >= d - 1) {
      const unsigned dual_workers =
          cubicalripser::worker_count(config.num_threads, lat.anchors, size_t{1} << 14);
      if (d == 2) {
        Dual(lat, edges, absent, false, dual_workers, config.interrupt, classes);
      } else {
        std::vector<Cube> facets;
        lat.list(static_cast<uint8_t>(d - 1), facets, &absent, config.num_threads);
        dual = std::make_unique<Dual>(
            lat, facets, absent, true, dual_workers, config.interrupt, classes);
      }
      std::vector<Cube>().swap(absent);
    }
    std::vector<uint64_t> tops_packed;
    if (maxdim == d) {
      std::vector<Cube> tops;
      lat.list(static_cast<uint8_t>(d), tops, &absent, config.num_threads);
      if (absent.empty() && !tops.empty()) {
        classes.push_back({static_cast<uint8_t>(d), tops.back(), Cube()});
        tops_packed.resize(tops.size());
        for (size_t i = 0; i < tops.size(); ++i)
          tops_packed[i] = tops[i].index;
      }
      std::vector<Cube>().swap(absent);
    }

    // Order classes identically to previous releases before row matching.
    std::sort(classes.begin(), classes.end(), [](const CellPair &a, const CellPair &b) {
      const bool a_dies = a.destroyer.index != NONE, b_dies = b.destroyer.index != NONE;
      if (a_dies != b_dies)
        return a_dies;
      const Cube &ca = a_dies ? a.destroyer : a.creator;
      const Cube &cb = b_dies ? b.destroyer : b.creator;
      if (ca.birth != cb.birth)
        return ca.birth < cb.birth;
      return a.dim != b.dim ? a.dim < b.dim : ca.index < cb.index;
    });

    const std::vector<uint32_t> matched =
        match_classes_to_pairs(classes, pairs, threshold, config.interrupt);

    const unsigned workers = cubicalripser::worker_count(config.num_threads, rows, 256);
    worker_spools.resize(workers);
    std::atomic<size_t> next_row{0};
    cubicalripser::parallel_blocks(
        workers, workers,
        [&](unsigned worker, size_t, size_t) {
          std::vector<uint64_t> local_spool;
          std::vector<uint32_t> rank_scratch;
          std::vector<Cube> cube_scratch;
          for (;;) {
            cubicalripser::check_interrupt(config.interrupt);
            const size_t begin = next_row.fetch_add(16);
            if (begin >= rows)
              break;
            const size_t end = std::min(rows, begin + 16);
            for (size_t r = begin; r < end; ++r) {
              const CellPair &c = classes[matched[r]];
              const size_t s0 = local_spool.size();
              if (c.dim == 1) {
                primal.cycle_packed(c.creator, rank_scratch, local_spool);
              } else if (c.dim == d - 1 && c.dim != 0) {
                dual->cycle_packed(c.creator, cube_scratch, local_spool);
              } else if (c.dim == d) {
                local_spool.insert(local_spool.end(), tops_packed.begin(), tops_packed.end());
              } else if (c.dim == 2) {
                between->append_packed(c.creator, local_spool);
              }
              if (local_spool.size() == s0)
                local_spool.push_back(c.creator.index);
              row_slices[r] = {worker, s0, local_spool.size() - s0};
            }
          }
          worker_spools[worker] = std::move(local_spool);
        },
        config.interrupt);
  }

  // Grid values, edges, forests, dual trees, and class tables are now freed.
  dcg->release_values();

  PackedRepresentativeCycles out;
  out.cols = cols;
  out.offsets.resize(rows + 1, 0u);
  for (size_t r = 0; r < rows; ++r) {
    const size_t len = row_slices[r].len;
    if (len > std::numeric_limits<size_t>::max() - out.offsets[r])
      throw std::length_error("representatives: total cell count overflows size_t");
    out.offsets[r + 1] = out.offsets[r] + len;
  }
  const size_t total_cells = out.offsets[rows];
  const unsigned decode_workers =
      cubicalripser::worker_count(config.num_threads, total_cells, size_t{1} << 15);

  if (!want_int32_table) {
    const size_t num_pages =
        total_cells == 0u
            ? 0u
            : ((total_cells - 1u) >> PackedRepresentativeCycles::kPageShift) + 1u;
    out.packed_pages.resize(num_pages);
    for (size_t p = 0; p < num_pages; ++p) {
      const size_t page_len =
          (p + 1u < num_pages)
              ? PackedRepresentativeCycles::kPageSize
              : (total_cells - (p << PackedRepresentativeCycles::kPageShift));
      out.packed_pages[p].reset(new uint64_t[page_len]);
    }
    cubicalripser::parallel_blocks(
        rows, decode_workers,
        [&](unsigned, size_t r_begin, size_t r_end) {
          for (size_t r = r_begin; r < r_end; ++r) {
            if (((r - r_begin) & 0x3fffu) == 0u)
              cubicalripser::check_interrupt(config.interrupt);
            const SpoolSlice &sl = row_slices[r];
            const uint64_t *src = worker_spools[sl.worker].data() + sl.start;
            size_t pos = out.offsets[r];
            size_t rem = sl.len;
            while (rem > 0u) {
              const size_t page = pos >> PackedRepresentativeCycles::kPageShift;
              const size_t off = pos & PackedRepresentativeCycles::kPageMask;
              const size_t take =
                  std::min(rem, PackedRepresentativeCycles::kPageSize - off);
              std::copy(src, src + take, out.packed_pages[page].get() + off);
              src += take;
              pos += take;
              rem -= take;
            }
          }
        },
        config.interrupt);
    return out;
  }

  if (total_cells > std::numeric_limits<size_t>::max() / (cols * sizeof(int32_t)))
    throw std::length_error("representatives: output cell table overflows size_t");

  out.cells.reset(new int32_t[total_cells ? total_cells * cols : 1u]);
  int32_t *const dst = out.cells.get();

  cubicalripser::parallel_blocks(
      rows, decode_workers,
      [&](unsigned, size_t r_begin, size_t r_end) {
        for (size_t r = r_begin; r < r_end; ++r) {
          if (((r - r_begin) & 0x3fffu) == 0u)
            cubicalripser::check_interrupt(config.interrupt);
          const SpoolSlice &sl = row_slices[r];
          const uint64_t *const src = worker_spools[sl.worker].data() + sl.start;
          int32_t *cell_out = dst + out.offsets[r] * cols;
          if (four_d) {
            for (size_t i = 0; i < sl.len; ++i, cell_out += 5) {
              const uint64_t idx = src[i];
              cell_out[0] = static_cast<int32_t>(idx & 0x7fffu);
              cell_out[1] = static_cast<int32_t>((idx >> 15) & 0x7fffu);
              cell_out[2] = static_cast<int32_t>((idx >> 30) & 0x7fffu);
              cell_out[3] = static_cast<int32_t>((idx >> 45) & 0x7fffu);
              cell_out[4] = static_cast<int32_t>((idx >> 60) & 0xfu);
            }
          } else {
            for (size_t i = 0; i < sl.len; ++i, cell_out += 4) {
              const uint64_t idx = src[i];
              cell_out[0] = static_cast<int32_t>(idx & 0x7fffu);
              cell_out[1] = static_cast<int32_t>((idx >> 15) & 0x7fffu);
              cell_out[2] = static_cast<int32_t>((idx >> 30) & 0x7fffu);
              cell_out[3] = static_cast<int32_t>((idx >> 60) & 0xfu);
            }
          }
        }
      },
      config.interrupt);

  return out;
}
