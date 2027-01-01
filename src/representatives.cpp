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

- k = 2 on a 4D grid: the reduction, for the 2-cells alone (SquareReduction).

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
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#include "critical_pairs.h"
#include "cubical_cells.h"
#include "dense_cubical_grids.h"
#include "interrupt.h"
#include "parallel.h"
#include "radix_sort.h"
#include "union_find.h"

namespace {

constexpr uint32_t kNoColumn = std::numeric_limits<uint32_t>::max();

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
  uint32_t anchors; // the anchors are numbered from 0 in the order of the index
  const double threshold;

  explicit Lattice(const DenseCubicalGrids &grid)
      : axes(std::max<uint8_t>(grid.dim, 2)),
        periodic(static_cast<uint8_t>(grid.config->periodic & ((1u << grid.dim) - 1u))),
        length{grid.ax, grid.ay, grid.az, grid.aw}, anchors(0), threshold(grid.threshold),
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

  // The k-cells below the threshold, from the oldest to the youngest, and the
  // others.
  void list(uint8_t k, std::vector<Cube> &present, std::vector<Cube> &absent) const {
    each_cell(k, [&](const Cube &cube) {
      (cube.birth < threshold ? present : absent).push_back(cube);
    });
    // The sort by birth keeps the order of the index.
    if (present.size() < 4096)
      std::sort(present.begin(), present.end(), older);
    else
      cubicalripser::radix_sort_cubes_by_u64(present, [](const Cube &cube) {
        return cubicalripser::double_to_monotone_uint(cube.birth);
      });
  }

private:
  const DenseCubicalGrids &g;
  const bool four_d;
};

struct Class {
  uint8_t dim;
  Cube creator;
  Cube destroyer; // of index NONE when the class never dies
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
  // `edges`, from the oldest to the youngest, must outlive this.
  Primal(const Lattice &lattice, const std::vector<Cube> &edges,
         cubicalripser::Interrupt *interrupt, std::vector<Class> &classes)
      : lat(lattice), edges(edges), forest(build(interrupt, classes)) {}

  void cycle(const Cube &b, std::vector<Cube> &out) const {
    uint32_t u, v;
    ends(b, u, v);
    out.push_back(b);
    while (u != v) {
      uint32_t &deeper = forest.depth[u] >= forest.depth[v] ? u : v;
      out.push_back(edges[forest.link[deeper]]);
      deeper = forest.parent[deeper];
    }
    std::sort(out.begin(), out.end(), older);
  }

private:
  const Lattice &lat;
  const std::vector<Cube> &edges;
  const Forest forest;

  void ends(const Cube &edge, uint32_t &u, uint32_t &v) const {
    std::array<uint32_t, 4> c = Lattice::anchor(edge);
    u = lat.number(c);
    c[edge.m()] = lat.next(c[edge.m()], edge.m());
    v = lat.number(c);
  }

  Forest build(cubicalripser::Interrupt *interrupt, std::vector<Class> &classes) const {
    std::vector<Cube> vertex(lat.anchors);
    for (uint32_t v = 0; v < lat.anchors; ++v)
      vertex[v] = lat.cell(lat.anchor(v), 0, 0);
    std::vector<uint32_t> up(lat.anchors);
    std::iota(up.begin(), up.end(), 0u);
    std::vector<Link> links;
    for (uint32_t i = 0; i < edges.size(); ++i) {
      if (i % (1u << 20) == 0)
        cubicalripser::check_interrupt(interrupt);
      uint32_t u, v;
      ends(edges[i], u, v);
      // A root is the oldest vertex of its component.
      const uint32_t ru = uf_find(up, u), rv = uf_find(up, v);
      if (ru == rv)
        continue;
      const uint32_t dying = older(vertex[ru], vertex[rv]) ? rv : ru;
      up[dying] = dying == ru ? rv : ru;
      links.push_back({u, v, i});
      if (vertex[dying].birth != edges[i].birth)
        classes.push_back({0, vertex[dying], edges[i]});
    }
    for (uint32_t v = 0; v < lat.anchors; ++v) {
      if (up[v] == v && vertex[v].birth < lat.threshold)
        classes.push_back({0, vertex[v], Cube()});
    }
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
  // Adds the classes to `classes`.  `cycles` prepares cycle(), on `workers`
  // threads.
  Dual(const Lattice &lattice, const std::vector<Cube> &facets,
       const std::vector<Cube> &absent, bool cycles, unsigned workers,
       cubicalripser::Interrupt *interrupt, std::vector<Class> &classes)
      : lat(lattice), fd(static_cast<uint8_t>(lattice.axes - 1)), outside(lattice.anchors) {
    const uint8_t all = static_cast<uint8_t>((1u << lat.axes) - 1u);
    for (uint8_t a = 0; a < lat.axes; ++a) {
      facet_type[a] = lat.type(fd, static_cast<uint8_t>(all & ~(1u << a)));
      across[facet_type[a]] = a;
      open_axes += lat.is_periodic(a) ? 0 : 1;
    }
    std::vector<Link> links;
    sweep(facets, absent, interrupt, classes, links);
    if (!cycles)
      return;
    // With every axis periodic, nothing joins the outside.
    tree = Forest(outside + 1, links, open_axes == 0 ? 0 : outside);
    std::vector<Link>().swap(links);
    number_subtrees();
    reach(workers);
    if (!windings.empty())
      find_winding_cycles(facets);
  }

  void cycle(const Cube &b, std::vector<Cube> &out) const {
    for (const Winding &w : windings) {
      if (w.facet.index == b.index) {
        out = w.cycle;
        return;
      }
    }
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
    // Blocks of nodes whose neighbors are all in this part are passed over,
    // many at once by the tree in `lowest` and `highest`: the part can be
    // much larger than the cycle.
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
    std::vector<const Winding *> more;
    for (const Winding &w : windings) {
      if (std::binary_search(out.begin(), out.end(), w.facet, older))
        more.push_back(&w);
    }
    for (const Winding *w : more)
      add_cells(out, w->cycle);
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
      std::array<uint32_t, 4> at = c;
      f(sides(at, m).low, at, m);
      at[a] = lat.next(c[a], a);
      f(sides(at, m).high, at, m);
    }
  }

  void reach(unsigned workers) {
    const uint32_t count = static_cast<uint32_t>(node.size());
    const uint32_t blocks = count / kBlock; // a part of a block is always visited
    while (leaves < blocks)
      leaves *= 2;
    lowest.assign(2 * static_cast<size_t>(leaves), kNoColumn);
    highest.assign(2 * static_cast<size_t>(leaves), 0);
    cubicalripser::parallel_blocks(blocks, workers, [&](unsigned, size_t begin, size_t end) {
      for (size_t b = begin; b < end; ++b) {
        uint32_t low = kNoColumn, high = 0;
        for (size_t i = b * kBlock; i < (b + 1) * kBlock; ++i) {
          if (node[i] == outside) // in no part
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
    std::array<uint32_t, 4> c = facet;
    Sides s{outside, outside, 0};
    if (lat.is_periodic(a)) {
      s.high = lat.number(c);
      c[a] = at == 0 ? lat.length[a] - 1 : at - 1;
      s.low = lat.number(c);
      s.step = static_cast<uint8_t>(open_axes == 0 && at == 0 ? 1u << a : 0u);
    } else {
      if (at + 1 != lat.length[a])
        s.high = lat.number(c);
      else
        s.step = open_axes == 1 ? 1 : 0;
      if (at != 0) {
        c[a] = at - 1;
        s.low = lat.number(c);
      }
    }
    return s;
  }

  void sweep(const std::vector<Cube> &facets, const std::vector<Cube> &absent,
             cubicalripser::Interrupt *interrupt, std::vector<Class> &classes,
             std::vector<Link> &links) {
    const uint32_t nodes = outside + 1;
    // The outside and the cells at or above the threshold keep the index NONE.
    std::vector<Cube> top(nodes);
    lat.each_cell(lat.axes, [&](const Cube &c) {
      if (c.birth < lat.threshold)
        top[lat.number(Lattice::anchor(c))] = c;
    });
    std::vector<uint32_t> up(nodes);
    std::iota(up.begin(), up.end(), 0u);
    const bool winds = open_axes < 2;
    std::vector<uint8_t> parity(winds ? nodes : 0, 0); // of the step in `up`
    const int bits = open_axes == 0 ? lat.axes : 1;
    uint8_t basis[4] = {0, 0, 0, 0};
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
      // A root is the youngest cell of its component.
      const bool ends0 = top[r0].index != NONE, ends1 = top[r1].index != NONE;
      const uint32_t dying =
          ends0 != ends1 ? (ends0 ? r0 : r1) : (older(top[r0], top[r1]) ? r0 : r1);
      up[dying] = dying == r0 ? r1 : r0;
      if (winds)
        parity[dying] = step;
      links.push_back({s.low, s.high, s.step});
      if (!present)
        return;
      if (!ends0 && !ends1)
        classes.push_back({fd, f, Cube()});
      else if (top[dying].birth != f.birth)
        classes.push_back({fd, f, top[dying]});
    };
    for (const Cube &f : absent)
      add(f, false);
    for (size_t i = facets.size(); i-- > 0;) {
      if (i % (1u << 20) == 0)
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

// The cycles of dimension 2 on a 4D grid, by the reduction of the boundaries
// of the 2-cells, from the oldest to the youngest.
class SquareReduction {
public:
  // For the classes of dimension 2 in `classes`.
  SquareReduction(const Lattice &lat, const std::vector<Cube> &edges,
                  const std::vector<Class> &classes, cubicalripser::Interrupt *interrupt) {
    std::vector<Cube> absent;
    lat.list(2, squares, absent);
    std::vector<Cube>().swap(absent);
    std::vector<bool> wanted(squares.size(), false);
    for (const Class &c : classes) {
      if (c.dim == 2)
        wanted[place(c.creator)] = true;
    }
    // The place of each edge in `edges`.
    std::vector<uint32_t> rank(static_cast<size_t>(lat.anchors) * lat.types(1), kNoColumn);
    auto slot = [&](const Cube &e) {
      return static_cast<size_t>(lat.anchors) * e.m() + lat.number(Lattice::anchor(e));
    };
    for (uint32_t i = 0; i < edges.size(); ++i)
      rank[slot(edges[i])] = i;
    auto boundary = [&](uint32_t square, std::vector<uint32_t> &out) {
      out.clear();
      lat.each_facet(squares[square], 2, [&](const Cube &e) { out.push_back(rank[slot(e)]); });
      std::sort(out.begin(), out.end());
    };

    std::vector<uint32_t> owner(edges.size(), kNoColumn); // the column of each pivot
    // The reduced columns that are not the boundary of their cell alone.
    std::vector<std::vector<uint32_t>> reduced(squares.size());
    chains.resize(squares.size());
    std::vector<uint32_t> column, chain, other, scratch;
    auto add = [&scratch](std::vector<uint32_t> &sum, const std::vector<uint32_t> &addon) {
      scratch.clear();
      std::set_symmetric_difference(sum.begin(), sum.end(), addon.begin(), addon.end(),
                                    std::back_inserter(scratch));
      sum.swap(scratch);
    };
    for (uint32_t i = 0; i < squares.size(); ++i) {
      if (i % 256 == 0)
        cubicalripser::check_interrupt(interrupt);
      if (!wanted[i] && creates_class_of_no_length(lat, squares[i]))
        continue;
      boundary(i, column);
      chain.assign(1, i);
      bool added = false;
      while (!column.empty() && owner[column.back()] != kNoColumn) {
        const uint32_t j = owner[column.back()];
        if (chains[j].empty()) {
          boundary(j, other);
          add(column, other);
          other.assign(1, j);
          add(chain, other);
        } else {
          add(column, reduced[j]);
          add(chain, chains[j]);
        }
        added = true;
      }
      if (!column.empty())
        owner[column.back()] = i;
      else if (!wanted[i])
        continue;
      if (added) {
        reduced[i].assign(column.begin(), column.end());
        chains[i].assign(chain.begin(), chain.end());
      }
    }
  }

  void cycle(const Cube &b, std::vector<Cube> &out) const {
    for (const uint32_t i : chains[place(b)])
      out.push_back(squares[i]);
  }

private:
  std::vector<Cube> squares;
  std::vector<std::vector<uint32_t>> chains; // empty for a square alone

  uint32_t place(const Cube &square) const {
    return static_cast<uint32_t>(
        std::lower_bound(squares.begin(), squares.end(), square, older) - squares.begin());
  }

  // Whether the square and its oldest cofacet are an apparent pair, so that
  // its column is zero and nobody asks for its cycle.
  static bool creates_class_of_no_length(const Lattice &lat, const Cube &square) {
    Cube cofacet; // the oldest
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

} // namespace

std::vector<CycleRepresentative>
compute_homology_representatives(DenseCubicalGrids *dcg, const Config &config) {
  if (dcg == nullptr)
    throw std::invalid_argument("representatives: missing cubical grid");
  const int maxdim =
      std::min<int>(std::max(0, config.maxdim), dcg->max_homology_dim());
  const Lattice lat(*dcg);
  const int d = lat.axes;

  std::vector<Class> classes;
  std::vector<Cube> edges, facets, absent;
  lat.list(1, edges, absent);
  const Primal primal(lat, edges, config.interrupt, classes);
  std::unique_ptr<const Dual> dual;
  std::unique_ptr<const SquareReduction> between;
  if (d > 2 && maxdim >= 1) {
    std::vector<CellPair> found;
    const uint8_t last = static_cast<uint8_t>(std::min(maxdim, d - 2));
    bool done = CriticalPairs::supports(*dcg);
    if (done) {
      CriticalPairs critical(*dcg, found, last);
      done = critical.dimension0();
      for (uint8_t k = 1; done && k <= last; ++k)
        critical.dimension(k);
    }
    if (!done)
      throw std::length_error("representatives: too many cells");
    for (const CellPair &p : found)
      classes.push_back({p.dim, p.creator, p.destroyer});
    if (d == 4 && maxdim >= 2)
      between = std::make_unique<SquareReduction>(lat, edges, classes, config.interrupt);
  }
  if (maxdim >= d - 1) {
    if (d == 2) {
      // Dimension 1 takes its cycles from the forest.
      Dual(lat, edges, absent, false, 1, config.interrupt, classes);
    } else {
      absent.clear();
      lat.list(static_cast<uint8_t>(d - 1), facets, absent);
      dual = std::make_unique<Dual>(
          lat, facets, absent, true,
          cubicalripser::worker_count(config.num_threads, lat.anchors, size_t{1} << 14),
          config.interrupt, classes);
      std::vector<Cube>().swap(facets);
    }
    std::vector<Cube>().swap(absent);
  }
  std::vector<Cube> tops;
  if (maxdim == d) {
    // The torus: a class when every top cell is there, born with the last.
    lat.list(static_cast<uint8_t>(d), tops, absent);
    if (absent.empty())
      classes.push_back({static_cast<uint8_t>(d), tops.back(), Cube()});
  }

  // Those that die by their destroyers, then the others by their creators, in
  // the order of the filtration.
  std::sort(classes.begin(), classes.end(), [](const Class &a, const Class &b) {
    const bool a_dies = a.destroyer.index != NONE, b_dies = b.destroyer.index != NONE;
    if (a_dies != b_dies)
      return a_dies;
    const Cube &ca = a_dies ? a.destroyer : a.creator;
    const Cube &cb = b_dies ? b.destroyer : b.creator;
    if (ca.birth != cb.birth)
      return ca.birth < cb.birth;
    return a.dim != b.dim ? a.dim < b.dim : ca.index < cb.index;
  });

  std::vector<CycleRepresentative> representatives(classes.size());
  const unsigned workers = cubicalripser::worker_count(config.num_threads, classes.size(), 256);
  std::atomic<size_t> next{0};
  cubicalripser::parallel_blocks(workers, workers, [&](unsigned, size_t, size_t) {
    std::vector<Cube> cells;
    for (;;) {
      cubicalripser::check_interrupt(config.interrupt);
      const size_t begin = next.fetch_add(16);
      if (begin >= classes.size())
        break;
      for (size_t i = begin; i < std::min(classes.size(), begin + 16); ++i) {
        const Class &c = classes[i];
        cells.clear();
        if (c.dim == 1)
          primal.cycle(c.creator, cells);
        else if (c.dim == d - 1 && c.dim != 0)
          dual->cycle(c.creator, cells);
        else if (c.dim == d)
          cells = tops;
        else if (c.dim == 2)
          between->cycle(c.creator, cells);
        if (cells.empty()) // a vertex, or a square alone
          cells.push_back(c.creator);
        CycleRepresentative &out = representatives[i];
        out.dim = c.dim;
        out.birth = c.creator.birth;
        out.death = c.destroyer.index != NONE ? c.destroyer.birth : dcg->threshold;
        out.cells.assign(cells.begin(), cells.end());
      }
    }
  }, config.interrupt);
  return representatives;
}
