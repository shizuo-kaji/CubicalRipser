/* SPDX-License-Identifier: LGPL-3.0-or-later
 * This file is part of CubicalRipser.
 * See LICENSE and COPYING in the project root for full license terms.
 */
/* The persistent homology computation shared by the CLI and the bindings. */

#include "persistence.h"

#include <algorithm>
#include <cctype>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "compute_pairs.h"
#include "critical_pairs.h"
#include "cube.h"
#include "dense_cubical_grids.h"
#include "joint_pairs.h"
#include "parallel.h"
#include "ph_2d.h"
#include "union_find.h"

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

// Whether the computation from critical cells is requested.  The
// CRIPSER_CRITICAL environment variable requests it when it is 1, true, yes
// or on, and refuses it when it is 0, false, no or off; otherwise the config
// decides.
bool wants_critical_cells(const Config &config) {
  static const int env = [] {
    const char *raw = std::getenv("CRIPSER_CRITICAL");
    if (raw == nullptr)
      return -1;
    std::string value;
    for (const char *c = raw; *c != '\0'; ++c) {
      if (!std::isspace(static_cast<unsigned char>(*c)))
        value += static_cast<char>(std::tolower(static_cast<unsigned char>(*c)));
    }
    if (value == "1" || value == "true" || value == "yes" || value == "on")
      return 1;
    if (value == "0" || value == "false" || value == "no" || value == "off")
      return 0;
    return -1;
  }();
  return env < 0 ? config.critical_cells : env != 0;
}

// The computation that lists only the cells in no apparent pair (the
// default).  False, with nothing appended to `pairs`, when it is not
// requested or leaves the input to the reduction of every cell.  `windings`
// is that of CriticalPairs::dimension0.
bool critical_cells(DenseCubicalGrids &dcg, std::vector<WritePairs> &pairs,
                    const Config &config, StageTimer &timer,
                    std::vector<Cube> *windings = nullptr) {
  if (!wants_critical_cells(config) || !CriticalPairs::supports(dcg))
    return false;
  static const char *const stage[] = {"", "Dimension 1", "Dimension 2",
                                      "Dimension 3", "Dimension 4"};
  CriticalPairs cp(dcg, pairs);
  if (!cp.dimension0(windings))
    return false;
  timer.report("Dimension 0");
  for (uint8_t d = 1; d <= config.maxdim; ++d) {
    cp.dimension(d);
    timer.report(stage[d]);
  }
  return true;
}

// H_0 by union-find over the axis-aligned edges of a built grid.
void union_find_h0(DenseCubicalGrids &dcg, std::vector<WritePairs> &pairs,
                   std::vector<Cube> &ctr) {
  JointPairs jp(&dcg, pairs);
  jp.enum_edges(ctr);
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
    uint32_t ru = uf_find_parity(parent, parity, u, pu);
    uint32_t rv = uf_find_parity(parent, parity, v, pv);
    if (ru != rv) {
      if (rank[ru] < rank[rv]) std::swap(ru, rv);
      parent[rv] = ru;
      parity[rv] = static_cast<uint8_t>(pu ^ pv ^ wrap);
      if (rank[ru] == rank[rv]) ++rank[ru];
      continue;
    }
    if (add_to_basis(basis, 4, static_cast<uint8_t>(pu ^ pv ^ wrap))) {
      jumps.push_back(*e);
      if (jumps.size() == grid.dim) break;
    }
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
template <typename Input>
Persistence top_dimension(const DenseCubicalGrids &dcg, const Input *values,
                          bool fortran_order, const Config &config,
                          StageTimer &timer,
                          std::vector<double> *owned_values) {
  Config dual = config;
  dual.tconstruction = !config.tconstruction;
  dual.embedded = !config.embedded;
  dual.maxdim = 0;
  dual.threshold = DBL_MAX;
  DenseCubicalGrids grid(dual, dcg.dim, dcg.ax, dcg.ay, dcg.az, dcg.aw);
  grid.gridFromArray(values, fortran_order);
  if (owned_values != nullptr)
    std::vector<double>().swap(*owned_values);

  const uint8_t all_axes = static_cast<uint8_t>((1u << grid.dim) - 1u);
  const uint8_t periodic = static_cast<uint8_t>(config.periodic & all_axes);
  int open_axes = 0; // axes that are not periodic
  for (uint8_t a = 0; a < grid.dim; ++a) open_axes += ((periodic >> a) & 1) == 0;

  Persistence result{{}, InputCoordinates(grid)};
  std::vector<WritePairs> &pairs = result.pairs; // H_0, then mapped in place
  std::vector<Cube> torus_classes;
  // H_0 of the dual, from its critical cells where the default computation
  // uses them (3D and 4D), with the same output.  In small input and noise,
  // fewer than four threads sort every edge sooner than they find the
  // apparent pairs.
  const size_t voxels = static_cast<size_t>(grid.ax) * grid.ay * grid.az * grid.aw;
  const bool in_parallel =
      cubicalripser::worker_count(config.num_threads, voxels, size_t{1} << 15) >= 4;
  const uint32_t length[4] = {grid.ax, grid.ay, grid.az, grid.aw};
  const bool winds = open_axes == 0 && *std::min_element(length, length + grid.dim) > 2;
  if (!(in_parallel && (open_axes != 0 || winds) &&
        critical_cells(grid, pairs, dual, timer, winds ? &torus_classes : nullptr))) {
    std::vector<Cube> ctr;
    JointPairs jp(&grid, pairs);
    jp.enum_edges(ctr);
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
                              p.birth_z, p.birth_w);
    } else {
      pairs[n++] = WritePairs(top, birth, config.threshold, p.death_x,
                              p.death_y, p.death_z, p.death_w, NO_VOXEL,
                              NO_VOXEL, NO_VOXEL, NO_VOXEL);
    }
  }
  pairs.erase(pairs.begin() + static_cast<std::ptrdiff_t>(n), pairs.end());
  for (const Cube &edge : torus_classes) {
    const double birth = -edge.birth;
    if (!(birth < config.threshold))
      continue;
    const auto b = grid.ParentVoxel(1, edge);
    pairs.emplace_back(top, birth, config.threshold, b[0], b[1], b[2], b[3],
                       NO_VOXEL, NO_VOXEL, NO_VOXEL, NO_VOXEL);
  }
  if (config.embedded && open_axes == 1 && -DBL_MAX < config.threshold) {
    pairs.emplace_back(top, -DBL_MAX, config.threshold, NO_VOXEL, NO_VOXEL,
                       NO_VOXEL, NO_VOXEL, NO_VOXEL, NO_VOXEL, NO_VOXEL,
                       NO_VOXEL);
  }
  return result;
}

// True when a value of the input, with the sign of the embedding, is -DBL_MAX
// or -inf.  Such a cell enters, but its counterpart in the dual of
// top_dimension, at DBL_MAX or +inf, never does: the dual is computed without
// a threshold, so its cells at DBL_MAX and above never enter.  The scan runs
// in blocks without an early exit inside them, so that it vectorizes.
template <typename Input>
bool enters_at_or_below_minus_dbl_max(const DenseCubicalGrids &dcg,
                                      const Input *values, bool embedded) {
  if constexpr (std::is_integral_v<Input>) return false;
  const size_t n =
      static_cast<size_t>(dcg.img_x) * dcg.img_y * dcg.img_z * dcg.img_w;
  constexpr size_t block = 4096;
  for (size_t begin = 0; begin < n; begin += block) {
    const size_t end = std::min(n, begin + block);
    bool found = false;
    if (embedded) {
      for (size_t i = begin; i < end; ++i) found |= values[i] >= DBL_MAX;
    } else {
      for (size_t i = begin; i < end; ++i) found |= values[i] <= -DBL_MAX;
    }
    if (found) return true;
  }
  return false;
}

template <typename Input>
Persistence compute_persistence_impl(DenseCubicalGrids &dcg,
                                     const Input *values, bool fortran_order,
                                     Config &config,
                                     std::vector<double> *owned_values) {
  if (config.maxdim < 0) {
    throw std::invalid_argument("maxdim must not be negative");
  }
  config.maxdim = std::min(config.maxdim, static_cast<int>(dcg.max_homology_dim()));
  StageTimer timer(config);
  bool top_only = false;
  bool planar_h1_only = false;
  if (config.method == ALEXANDER) {
    if (dcg.dim == 2) {
      // 2D H_1 is computed directly by the dual square sweep in ph_2d.cpp,
      // matching the H_1 rows of the ordinary 2D computation byte for byte.
      config.method = LINKFIND;
      config.maxdim = 1;
      planar_h1_only = true;
    } else {
      const uint32_t shape[4] = {dcg.ax, dcg.ay, dcg.az, dcg.aw};
      const uint8_t all_axes = static_cast<uint8_t>((1u << dcg.dim) - 1u);
      // On the 3- and 4-torus, the classes of the torus come from winding
      // parities, which are F_2 (winding_rank_jumps).  With an axis that is not
      // periodic the outside carries every winding.
      const bool torus_over_f2 =
          config.modulus == 2 || (config.periodic & all_axes) != all_axes;
      if (dcg.dim > 2 &&
          std::all_of(shape, shape + dcg.dim, [](uint32_t n) { return n > 1; }) &&
          torus_over_f2 &&
          !enters_at_or_below_minus_dbl_max(dcg, values, config.embedded)) {
        Persistence result = top_dimension(dcg, values, fortran_order, config,
                                           timer, owned_values);
        timer.report("Top dimension");
        return result;
      }
      // The duality needs the input to span all d axes, and values above
      // -DBL_MAX.  For 1D input, with an axis of length 1, with a value at
      // -DBL_MAX or -inf, and for the 3- and 4-torus over F_p, compute every
      // dimension and keep the top one.
      config.method = LINKFIND;
      config.maxdim = static_cast<uint8_t>(dcg.dim - 1);
      top_only = true;
    }
  }

  dcg.gridFromArray(values, fortran_order);
  if (owned_values != nullptr)
    std::vector<double>().swap(*owned_values);
  Persistence result{{}, InputCoordinates(dcg)};
  std::vector<WritePairs> &pairs = result.pairs;

  if (dcg.takes2dPath()) {
    // 1D and 2D: dedicated union-find path for H_0 and H_1 (and H_2 of the
    // 2-torus); 1D input with a periodic axis takes the general path.
    compute_PH_2d(&dcg, pairs, config, planar_h1_only);
    timer.report(planar_h1_only ? "Top dimension" : "Computation");
  } else if (critical_cells(dcg, pairs, config, timer)) {
    // Done: 3D/4D input, from the cells in no apparent pair.
  } else {
    // H_0 by union-find over the axis-aligned edges, then one cohomology
    // reduction per dimension.
    std::vector<Cube> ctr;
    union_find_h0(dcg, pairs, ctr);
    timer.report("Dimension 0");
    if (config.maxdim > 0) {
      ComputePairs cp(&dcg, pairs);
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
  if (!config.representatives)
    dcg.release_values();
  if (top_only) {
    const uint8_t top = static_cast<uint8_t>(dcg.dim - 1);
    pairs.erase(std::remove_if(pairs.begin(), pairs.end(),
                               [top](const WritePairs &p) { return p.dim != top; }),
                pairs.end());
  }
  return result;
}

} // namespace

template <typename Input>
Persistence compute_persistence(DenseCubicalGrids &dcg, const Input *values,
                                bool fortran_order, Config &config) {
  return compute_persistence_impl(dcg, values, fortran_order, config, nullptr);
}

Persistence compute_persistence(DenseCubicalGrids &dcg,
                                std::vector<double> values,
                                bool fortran_order, Config &config) {
  return compute_persistence_impl(dcg, values.data(), fortran_order, config,
                                  &values);
}

void write_pair_rows(const Persistence &ph, size_t first, size_t count,
                     double *dst, size_t columns, bool inf_cutoff,
                     int num_threads, cubicalripser::Interrupt *interrupt) {
  if (count == 0)
    return;
  const WritePairs *const src = ph.pairs.data() + first;
  const InputCoordinates coords = ph.input_voxel;
  const size_t axes = (columns > 3) ? (columns - 3) / 2 : 0;
  const unsigned workers =
      cubicalripser::worker_count(num_threads, count, size_t{1} << 15);
  cubicalripser::parallel_blocks(
      count, workers,
      [src, dst, coords, columns, axes, inf_cutoff, interrupt](
          unsigned, size_t begin, size_t end) {
        constexpr size_t kBlock = size_t{1} << 16;
        constexpr double kInf = std::numeric_limits<double>::infinity();
        for (size_t i = begin; i < end;) {
          cubicalripser::check_interrupt(interrupt);
          for (const size_t stop = i + std::min(kBlock, end - i); i < stop;
               ++i) {
            const WritePairs &p = src[i];
            double *const row = dst + i * columns;
            row[0] = p.dim;
            row[1] = p.birth;
            row[2] = (inf_cutoff && p.death >= DBL_MAX / 2) ? kInf : p.death;
            if (axes == 0)
              continue;
            const auto b =
                coords(p.birth_x, p.birth_y, p.birth_z, p.birth_w);
            const auto d =
                coords(p.death_x, p.death_y, p.death_z, p.death_w);
            for (size_t a = 0; a < axes; ++a) {
              row[3 + a] = static_cast<double>(b[a]);
              row[3 + axes + a] = static_cast<double>(d[a]);
            }
          }
        }
      },
      interrupt);
}

template Persistence compute_persistence(DenseCubicalGrids &, const double *, bool, Config &);
template Persistence compute_persistence(DenseCubicalGrids &, const float *, bool, Config &);
template Persistence compute_persistence(DenseCubicalGrids &, const uint8_t *, bool, Config &);
template Persistence compute_persistence(DenseCubicalGrids &, const int16_t *, bool, Config &);
template Persistence compute_persistence(DenseCubicalGrids &, const uint16_t *, bool, Config &);
template Persistence compute_persistence(DenseCubicalGrids &, const int32_t *, bool, Config &);

double checked_threshold(double threshold) {
  if (std::isnan(threshold)) {
    throw std::invalid_argument("threshold must not be NaN");
  }
  return std::min(threshold, DBL_MAX);
}

uint32_t checked_modulus(int64_t p) {
  bool prime = p >= 2 && p < (int64_t{1} << 31);
  for (int64_t d = 2; prime && d * d <= p; ++d) {
    prime = p % d != 0;
  }
  if (!prime) {
    throw std::invalid_argument("coeff must be a prime below 2^31, got " +
                                std::to_string(p));
  }
  return static_cast<uint32_t>(p);
}

InputCoordinates::InputCoordinates(const DenseCubicalGrids &dcg)
    : pad_{(dcg.ax - dcg.img_x) / 2, (dcg.ay - dcg.img_y) / 2,
           (dcg.az - dcg.img_z) / 2, (dcg.aw - dcg.img_w) / 2},
      size_{dcg.img_x, dcg.img_y, dcg.img_z, dcg.img_w} {}
