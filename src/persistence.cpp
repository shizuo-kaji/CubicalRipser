/* The persistent homology computation shared by the CLI and the bindings. */

#include "persistence.h"

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#include "compute_pairs.h"
#include "cube.h"
#include "dense_cubical_grids.h"
#include "joint_pairs.h"
#include "ph_2d.h"

namespace {

class StageTimer {
public:
  explicit StageTimer(const Config &config) : verbose_(config.verbose) {}
  void report(const char *stage) {
    if (!verbose_)
      return;
    const auto now = std::chrono::steady_clock::now();
    std::cout << stage << " took "
              << std::chrono::duration_cast<std::chrono::milliseconds>(now - start_).count()
              << " [msec]" << std::endl;
    start_ = now;
  }

private:
  bool verbose_;
  std::chrono::steady_clock::time_point start_ = std::chrono::steady_clock::now();
};

// Edge types for H_0.  1D input under the T-construction is a strip one
// square wide, whose two rows of vertices are joined by y-edges.
std::vector<uint8_t> h0_edge_types(const DenseCubicalGrids &dcg,
                                   const Config &config) {
  std::vector<uint8_t> edge_types(
      (dcg.dim == 1 && config.tconstruction) ? 2 : dcg.dim);
  std::iota(edge_types.begin(), edge_types.end(), uint8_t{0});
  return edge_types;
}

// H_0 by union-find over the axis-aligned edges of a built grid.
void union_find_h0(DenseCubicalGrids &dcg, std::vector<WritePairs> &pairs,
                   std::vector<Cube> &ctr, Config &config) {
  JointPairs jp(&dcg, pairs, config);
  jp.enum_edges(h0_edge_types(dcg, config), ctr);
  jp.joint_pairs_main(ctr);
}

// On a grid with every axis periodic, the edges (of `edges`, sorted as
// enum_edges sorts them) at which the cycles of the edges so far first span
// one more dimension of H_1 of the torus over F_2.  A cycle is counted by its
// winding parities, bit a for axis a.  A union-find keeps the parity from
// each vertex to its root; an edge within one component closes a cycle of
// parity(u) ^ wrap ^ parity(v), wrap marking an edge from the last
// coordinate to the first.
std::vector<Cube> winding_rank_jumps(const DenseCubicalGrids &grid,
                                     const std::vector<Cube> &edges) {
  const uint32_t len[4] = {grid.ax, grid.ay, grid.az, grid.aw};
  const size_t count = static_cast<size_t>(len[0]) * len[1] * len[2] * len[3];
  std::vector<uint32_t> parent(count);
  std::iota(parent.begin(), parent.end(), uint32_t{0});
  std::vector<uint8_t> parity(count, 0); // to the parent
  std::vector<uint8_t> rank(count, 0);
  auto find = [&](uint32_t x, uint8_t &to_root) {
    uint32_t root = x;
    uint8_t acc = 0;
    while (parent[root] != root) {
      acc ^= parity[root];
      root = parent[root];
    }
    to_root = acc;
    while (parent[x] != root) { // compress the path
      const uint32_t next = parent[x];
      const uint8_t step = parity[x];
      parent[x] = root;
      parity[x] = acc;
      acc ^= step;
      x = next;
    }
    return root;
  };
  auto index = [&](const uint32_t c[4]) {
    return static_cast<uint32_t>(
        c[0] + static_cast<size_t>(len[0]) *
                   (c[1] + static_cast<size_t>(len[1]) *
                               (c[2] + static_cast<size_t>(len[2]) * c[3])));
  };
  uint8_t basis[4] = {0, 0, 0, 0}; // basis[b] has highest bit b
  std::vector<Cube> jumps;
  for (auto e = edges.rbegin(); e != edges.rend(); ++e) { // increasing birth
    uint32_t c[4] = {e->x(), e->y(), e->z(), grid.dim >= 4 ? e->w() : 0u};
    const uint8_t m = e->m();
    const uint32_t u = index(c);
    uint8_t wrap = 0;
    if (++c[m] == len[m]) {
      c[m] = 0;
      wrap = static_cast<uint8_t>(1u << m);
    }
    const uint32_t v = index(c);
    uint8_t pu = 0, pv = 0;
    uint32_t ru = find(u, pu);
    uint32_t rv = find(v, pv);
    if (ru != rv) {
      if (rank[ru] < rank[rv]) std::swap(ru, rv);
      parent[rv] = ru;
      parity[rv] = static_cast<uint8_t>(pu ^ pv ^ wrap);
      if (rank[ru] == rank[rv]) ++rank[ru];
      continue;
    }
    uint8_t w = static_cast<uint8_t>(pu ^ pv ^ wrap);
    for (int b = 3; b >= 0 && w != 0; --b) {
      if (((w >> b) & 1) == 0) continue;
      if (basis[b] == 0) {
        basis[b] = w;
        jumps.push_back(*e);
        break;
      }
      w ^= basis[b];
    }
    if (jumps.size() == grid.dim) break;
  }
  return jumps;
}

// The top dimension d - 1 by duality: its classes for one construction of the
// input are the H_0 classes of the other construction with the embedding
// flipped, with (birth, death) mapped to (-death, -birth) and creator and
// destroyer exchanged.  This is Alexander duality in the sphere, and with
// periodic axes the duality of the torus they form (times the other axes).
// One H_0 class of the dual has no counterpart (its H_0 is reduced) unless
// the input is embedded with an axis that is not periodic: the outside of the
// embedding is then a component of its own.  The embedding pads only axes
// that are not periodic.  With exactly one such axis, it gives two boundary
// layers; in the dual without the input embedded, one of them dies when
// they meet, which is the birth of a class that never dies, and with the
// input embedded, the layers carry one class each, born at -DBL_MAX, of which
// one never dies.  With every axis periodic, the d classes of the torus never
// die and are born where the cycles of the dual first span one more dimension
// of H_1 of the torus (winding_rank_jumps).
// The dual is computed without the threshold; truncating at it keeps the
// classes born below it and ends the others' lives there.
Persistence top_dimension(const DenseCubicalGrids &dcg, const double *values,
                          bool fortran_order, const Config &config) {
  Config dual = config;
  dual.tconstruction = !config.tconstruction;
  dual.embedded = !config.embedded;
  dual.maxdim = 0;
  dual.print = false;
  dual.threshold = DBL_MAX;
  DenseCubicalGrids grid(dual, dcg.dim, dcg.ax, dcg.ay, dcg.az, dcg.aw);
  grid.gridFromArray(values, dual.embedded, fortran_order);
  grid.finalisePadding();

  const uint8_t all_axes = static_cast<uint8_t>((1u << grid.dim) - 1u);
  const uint8_t periodic = static_cast<uint8_t>(config.periodic & all_axes);
  int open_axes = 0; // axes that are not periodic
  for (uint8_t a = 0; a < grid.dim; ++a) open_axes += ((periodic >> a) & 1) == 0;

  Persistence result{{}, InputCoordinates(grid)};
  std::vector<WritePairs> &pairs = result.pairs; // H_0, then mapped in place
  std::vector<Cube> torus_classes;
  {
    std::vector<Cube> ctr;
    JointPairs jp(&grid, pairs, dual);
    jp.enum_edges(h0_edge_types(grid, dual), ctr);
    if (open_axes == 0) torus_classes = winding_rank_jumps(grid, ctr);
    jp.joint_pairs_main(ctr);
  }
  const uint8_t top = static_cast<uint8_t>(grid.dim - 1);
  const bool reduced = !config.embedded || open_axes == 0;
  size_t n = 0;
  for (size_t i = 0; i < pairs.size(); ++i) {
    const WritePairs &p = pairs[i];
    const double birth = -p.death;
    const double death = -p.birth;
    if ((reduced && p.death_x == NO_VOXEL) || !(birth < config.threshold))
      continue;
    if (death < config.threshold) {
      pairs[n++] = WritePairs(top, birth, death, p.death_x, p.death_y,
                              p.death_z, p.death_w, p.birth_x, p.birth_y,
                              p.birth_z, p.birth_w, config.print);
    } else {
      pairs[n++] = WritePairs(top, birth, config.threshold, p.death_x,
                              p.death_y, p.death_z, p.death_w, NO_VOXEL,
                              NO_VOXEL, NO_VOXEL, NO_VOXEL, config.print);
    }
  }
  pairs.erase(pairs.begin() + static_cast<std::ptrdiff_t>(n), pairs.end());
  for (const Cube &edge : torus_classes) {
    const double birth = -edge.birth;
    if (!(birth < config.threshold))
      continue;
    const auto b = grid.ParentVoxel(1, edge);
    pairs.emplace_back(top, birth, config.threshold, b[0], b[1], b[2], b[3],
                       NO_VOXEL, NO_VOXEL, NO_VOXEL, NO_VOXEL, config.print);
  }
  if (config.embedded && open_axes == 1) {
    pairs.emplace_back(top, -DBL_MAX, config.threshold, NO_VOXEL, NO_VOXEL,
                       NO_VOXEL, NO_VOXEL, NO_VOXEL, NO_VOXEL, NO_VOXEL,
                       NO_VOXEL, config.print);
  }
  return result;
}

} // namespace

Persistence compute_persistence(DenseCubicalGrids &dcg, const double *values,
                                bool fortran_order, Config &config) {
  if (config.maxdim < 0) {
    throw std::invalid_argument("maxdim must not be negative");
  }
  config.maxdim = std::min(config.maxdim, static_cast<int>(dcg.max_homology_dim()));
  StageTimer timer(config);
  bool top_only = false;
  if (config.method == ALEXANDER) {
    const uint32_t shape[4] = {dcg.ax, dcg.ay, dcg.az, dcg.aw};
    if (dcg.dim > 1 && std::all_of(shape, shape + dcg.dim,
                                   [](uint32_t n) { return n > 1; })) {
      Persistence result = top_dimension(dcg, values, fortran_order, config);
      timer.report("Top dimension");
      return result;
    }
    // The duality needs the input to span all d axes.  For 1D input and with
    // an axis of length 1, compute every dimension and keep the top one.
    config.method = LINKFIND;
    config.maxdim = static_cast<uint8_t>(dcg.dim - 1);
    top_only = true;
  }

  dcg.gridFromArray(values, config.embedded, fortran_order);
  dcg.finalisePadding();
  Persistence result{{}, InputCoordinates(dcg)};
  std::vector<WritePairs> &pairs = result.pairs;

  if (dcg.dim <= 2 && dcg.az == 1 && dcg.aw == 1 &&
      compute_PH_2d(&dcg, pairs, config)) {
    // 1D and 2D: dedicated union-find path for H_0 and H_1 (and H_2 of the
    // 2-torus); 1D input with a periodic axis takes the general path.
    timer.report("Computation");
  } else {
    // H_0 by union-find over the axis-aligned edges, then one cohomology
    // reduction per dimension.
    std::vector<Cube> ctr;
    union_find_h0(dcg, pairs, ctr, config);
    timer.report("Dimension 0");
    if (config.maxdim > 0) {
      ComputePairs cp(&dcg, pairs, config);
      cp.compute_pairs_main(ctr); // the edges left by union-find
      timer.report("Dimension 1");
      // Up to dim - 1, or dim when every axis is periodic.
      static const char *const stage[] = {"", "", "Dimension 2", "Dimension 3",
                                          "Dimension 4"};
      for (uint8_t d = 2; d <= config.maxdim; ++d) {
        cp.assemble_columns_to_reduce(ctr, d);
        cp.compute_pairs_main(ctr);
        timer.report(stage[d]);
      }
    }
  }
  if (top_only) {
    const uint8_t top = static_cast<uint8_t>(dcg.dim - 1);
    pairs.erase(std::remove_if(pairs.begin(), pairs.end(),
                               [top](const WritePairs &p) { return p.dim != top; }),
                pairs.end());
  }
  return result;
}

double checked_threshold(double threshold) {
  if (std::isnan(threshold)) {
    throw std::invalid_argument("threshold must not be NaN");
  }
  return std::min(threshold, DBL_MAX);
}

InputCoordinates::InputCoordinates(const DenseCubicalGrids &dcg)
    : pad_{(dcg.ax - dcg.img_x) / 2, (dcg.ay - dcg.img_y) / 2,
           (dcg.az - dcg.img_z) / 2, (dcg.aw - dcg.img_w) / 2},
      size_{dcg.img_x, dcg.img_y, dcg.img_z, dcg.img_w} {}
