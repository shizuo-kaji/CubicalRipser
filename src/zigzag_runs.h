/* SPDX-License-Identifier: LGPL-3.0-or-later
 * This file is part of CubicalRipser.
 * See LICENSE and COPYING in the project root for full license terms.
 */
/* zigzag_runs.h

Presence runs of the cells of a cubical grid along a zigzag of mask frames.

A spatial cell is an anchor point x of the grid together with a set S of axes
(a bitmask); it spans x + [0,1]^S.  Its slot id is slot(S) * anchors + linear(x),
where slots are ordered by nondecreasing cell dimension so all facet types
(dimension < max_cell_dim) precede the top-dimensional cell types.  A run is a
maximal interval of coarse positions (see zigzag.h) on which the cell is
present.  FastZigzag treats every run as a distinct cell, so the runs are the
cells of the up-down filtration: additions in the order runs start, deletions
in the order they end.
*/

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "interrupt.h"
#include "zigzag.h"

constexpr uint32_t ZIGZAG_NO_RUN = std::numeric_limits<uint32_t>::max();

struct ZigzagCellGrid {
  uint8_t dim{0};              // spatial dimension d
  uint8_t max_cell_dim{0};     // highest cell dimension stored (1..d)
  uint8_t active_types{0};     // count of stored cell types
  uint8_t facet_types{0};      // count of cell types with dimension < max_cell_dim
  uint8_t slot_to_axes[8]{};   // slot index -> axis bitmask S
  uint8_t axes_to_slot[8]{};   // axis bitmask S -> slot index (0xff if omitted)
  uint32_t extent[3]{1, 1, 1}; // anchor-grid size per axis (1 if unused)
  uint64_t stride[3]{1, 1, 1}; // linear-anchor stride per axis
  uint64_t anchors{1};         // number of anchor points

  static constexpr uint8_t type_dim[8] = {0, 1, 1, 2, 1, 2, 2, 3};

  uint64_t cell_id(uint8_t axes_mask, uint64_t anc) const {
    return static_cast<uint64_t>(axes_to_slot[axes_mask]) * anchors + anc;
  }
  uint8_t slot(uint64_t cell) const {
    return static_cast<uint8_t>(cell / anchors);
  }
  uint8_t axes(uint64_t cell) const { return slot_to_axes[slot(cell)]; }
  uint64_t anchor(uint64_t cell) const { return cell % anchors; }
  uint32_t coord(uint64_t anc, int axis) const {
    return static_cast<uint32_t>((anc / stride[axis]) % extent[axis]);
  }
  uint8_t cell_dim(uint64_t cell) const { return type_dim[axes(cell)]; }
};

struct ZigzagDimSpan {
  uint32_t pos;
  uint32_t begin;
  uint32_t dense_base;
  uint32_t count;
};

struct ZigzagRunTable {
  static constexpr size_t kMaxDensePositions = 32768;

  ZigzagCellGrid grid;
  uint32_t num_runs_{0};
  size_t num_positions_{0};
  bool narrow_cell_{true};
  bool narrow_pos_{true};
  bool sparse_pos_{false};

  // Compact structure-of-arrays run attributes in addition order:
  // by start, then cell dimension, then axis bitmask, then linear anchor.
  std::vector<uint32_t> cell32;
  std::vector<uint64_t> cell64;
  std::vector<uint16_t> start16;
  std::vector<uint16_t> end16;
  std::vector<uint32_t> start32;
  std::vector<uint32_t> end32;
  // Index of each run in deletion_order (allocated only when max_cell_dim >= 2).
  std::vector<uint32_t> deletion;
  // Run ids by end, then decreasing cell dimension, then axis bitmask, then anchor.
  std::vector<uint32_t> deletion_order;

  // CSR of runs per facet cell (slot < grid.facet_types), ordered by start.
  std::vector<uint32_t> cell_offset;
  std::vector<uint32_t> cell_runs;

  // Per-dimension dense numbering tables (allocated only for d <= max_cell_dim;
  // dense when num_positions_ <= kMaxDensePositions, sparse spans otherwise so
  // memory never grows with T on long sequences with few transitions).
  uint32_t dim_count[4]{0, 0, 0, 0};
  std::array<std::vector<uint32_t>, 4> add_dim_run_begin;
  std::array<std::vector<uint32_t>, 4> add_dim_dense_base; // length num_positions_ + 1
  std::array<std::vector<uint32_t>, 4> del_dim_order_begin;
  std::array<std::vector<uint32_t>, 4> del_dim_dense_base; // length num_positions_ + 1
  std::array<std::vector<ZigzagDimSpan>, 4> add_spans;
  std::array<std::vector<ZigzagDimSpan>, 4> del_spans;

  uint32_t num_runs() const { return num_runs_; }
  size_t num_positions() const { return num_positions_; }

  uint64_t run_cell(uint32_t r) const {
    return narrow_cell_ ? static_cast<uint64_t>(cell32[r]) : cell64[r];
  }
  uint32_t run_start(uint32_t r) const {
    return narrow_pos_ ? static_cast<uint32_t>(start16[r]) : start32[r];
  }
  uint32_t run_end(uint32_t r) const {
    return narrow_pos_ ? static_cast<uint32_t>(end16[r]) : end32[r];
  }
  uint32_t run_deletion(uint32_t r) const { return deletion[r]; }
  uint8_t run_axes(uint32_t r) const { return grid.axes(run_cell(r)); }
  uint64_t run_anchor(uint32_t r) const { return grid.anchor(run_cell(r)); }
  uint8_t run_dim(uint32_t r) const { return grid.cell_dim(run_cell(r)); }

  // Order-preserving bijection between d-dimensional run ids and [0, dim_count[d]).
  uint32_t add_dense_id(uint8_t d, uint32_t r) const {
    const uint32_t p = run_start(r);
    if (!sparse_pos_)
      return add_dim_dense_base[d][p] + (r - add_dim_run_begin[d][p]);
    const auto &sp = add_spans[d];
    const auto it = std::lower_bound(
        sp.begin(), sp.end(), p,
        [](const ZigzagDimSpan &s, uint32_t pos) { return s.pos < pos; });
    return it->dense_base + (r - it->begin);
  }

  uint32_t run_from_add_dense(uint8_t d, uint32_t dense_id) const {
    if (!sparse_pos_) {
      const auto &base = add_dim_dense_base[d];
      const auto it = std::upper_bound(base.begin(), base.end(), dense_id);
      const size_t p = static_cast<size_t>((it - base.begin()) - 1);
      return add_dim_run_begin[d][p] + (dense_id - base[p]);
    }
    const auto &sp = add_spans[d];
    const auto it = std::upper_bound(
        sp.begin(), sp.end(), dense_id,
        [](uint32_t id, const ZigzagDimSpan &s) { return id < s.dense_base; });
    const ZigzagDimSpan &s = *(it - 1);
    return s.begin + (dense_id - s.dense_base);
  }

  // Order-preserving bijection between d-dimensional deletion slots and [0, dim_count[d]).
  uint32_t del_dense_id(uint8_t d, uint32_t r) const {
    const uint32_t p = run_end(r);
    if (!sparse_pos_)
      return del_dim_dense_base[d][p] + (deletion[r] - del_dim_order_begin[d][p]);
    const auto &sp = del_spans[d];
    const auto it = std::lower_bound(
        sp.begin(), sp.end(), p,
        [](const ZigzagDimSpan &s, uint32_t pos) { return s.pos < pos; });
    return it->dense_base + (deletion[r] - it->begin);
  }

  uint32_t del_index_from_del_dense(uint8_t d, uint32_t del_dense) const {
    if (!sparse_pos_) {
      const auto &base = del_dim_dense_base[d];
      const auto it = std::upper_bound(base.begin(), base.end(), del_dense);
      const size_t p = static_cast<size_t>((it - base.begin()) - 1);
      return del_dim_order_begin[d][p] + (del_dense - base[p]);
    }
    const auto &sp = del_spans[d];
    const auto it = std::upper_bound(
        sp.begin(), sp.end(), del_dense,
        [](uint32_t id, const ZigzagDimSpan &s) { return id < s.dense_base; });
    const ZigzagDimSpan &s = *(it - 1);
    return s.begin + (del_dense - s.dense_base);
  }

  // Iterates non-empty start-position spans of dimension d in increasing order:
  // calls fn(run_begin, dense_base, count).
  template <class Fn> void for_each_add_span(uint8_t d, Fn &&fn) const {
    if (!sparse_pos_) {
      for (size_t p = 0; p < num_positions_; ++p) {
        const uint32_t dense0 = add_dim_dense_base[d][p];
        const uint32_t cnt = add_dim_dense_base[d][p + 1U] - dense0;
        if (cnt != 0U)
          fn(add_dim_run_begin[d][p], dense0, cnt);
      }
      return;
    }
    for (const ZigzagDimSpan &s : add_spans[d])
      fn(s.begin, s.dense_base, s.count);
  }

  // Iterates non-empty end-position spans of dimension d in reverse position
  // order: calls fn(del_order_begin, del_dense_end, count).
  template <class Fn> void for_each_del_span_rev(uint8_t d, Fn &&fn) const {
    if (!sparse_pos_) {
      for (size_t p = num_positions_; p-- > 0;) {
        const uint32_t dense1 = del_dim_dense_base[d][p + 1U];
        const uint32_t cnt = dense1 - del_dim_dense_base[d][p];
        if (cnt != 0U)
          fn(del_dim_order_begin[d][p], dense1, cnt);
      }
      return;
    }
    const auto &sp = del_spans[d];
    for (size_t i = sp.size(); i-- > 0;) {
      const ZigzagDimSpan &s = sp[i];
      fn(s.begin, s.dense_base + s.count, s.count);
    }
  }

  // Iterates reverse deletion positions for dimensions 0 and 1 together,
  // emitting 0-cell spans before 1-cell spans at each end position.
  template <class OnVerts, class OnEdges>
  void for_each_del_01_pos_rev(OnVerts &&on_verts, OnEdges &&on_edges) const {
    if (!sparse_pos_) {
      for (size_t p = num_positions_; p-- > 0;) {
        const uint32_t c0 =
            del_dim_dense_base[0][p + 1U] - del_dim_dense_base[0][p];
        if (c0 != 0U)
          on_verts(del_dim_order_begin[0][p], c0);
        const uint32_t dense1_end = del_dim_dense_base[1][p + 1U];
        const uint32_t c1 = dense1_end - del_dim_dense_base[1][p];
        if (c1 != 0U)
          on_edges(del_dim_order_begin[1][p], dense1_end, c1);
      }
      return;
    }
    size_t i0 = del_spans[0].size();
    size_t i1 = del_spans[1].size();
    while (i0 > 0 || i1 > 0) {
      const uint32_t p0 = (i0 > 0) ? del_spans[0][i0 - 1U].pos : 0U;
      const uint32_t p1 = (i1 > 0) ? del_spans[1][i1 - 1U].pos : 0U;
      const uint32_t p =
          (i0 == 0) ? p1 : ((i1 == 0) ? p0 : std::max(p0, p1));
      if (i0 > 0 && p0 == p) {
        const ZigzagDimSpan &s0 = del_spans[0][--i0];
        on_verts(s0.begin, s0.count);
      }
      if (i1 > 0 && p1 == p) {
        const ZigzagDimSpan &s1 = del_spans[1][--i1];
        on_edges(s1.begin, s1.dense_base + s1.count, s1.count);
      }
    }
  }

  // Calls f(q) for the run q of each facet of run r's cell that is alive when
  // r starts, i.e. the boundary of r in the up-down filtration.  Such a run
  // always exists and contains all of r, since a face is present wherever its
  // coface is.
  template <class F> void for_each_face_run(uint32_t r, F &&f) const {
    const uint64_t cell = run_cell(r);
    const uint32_t start = run_start(r);
    const uint8_t axes = grid.axes(cell);
    const uint64_t anchor = grid.anchor(cell);
    for (int a = 0; a < grid.dim; ++a) {
      if ((axes & (1U << a)) == 0U)
        continue;
      const uint64_t face_base =
          static_cast<uint64_t>(grid.axes_to_slot[axes & ~(1U << a)]) *
          grid.anchors;
      f(face_run_at(face_base + anchor, start));
      f(face_run_at(face_base + anchor + grid.stride[a], start));
    }
  }

  // Fast facet lookup when existence of a run containing `position` is known.
  uint32_t face_run_at(uint64_t face_cell, uint32_t position) const {
    const uint32_t first_idx = cell_offset[face_cell];
    const uint32_t last_idx = cell_offset[face_cell + 1U];
    const uint32_t count = last_idx - first_idx;
    if (count == 1U)
      return cell_runs[first_idx];
    if (count <= 4U) {
      uint32_t idx = last_idx - 1U;
      while (idx > first_idx && run_start(cell_runs[idx]) > position)
        --idx;
      return cell_runs[idx];
    }
    const auto first = cell_runs.begin() + first_idx;
    const auto last = cell_runs.begin() + last_idx;
    auto it = std::upper_bound(
        first, last, position,
        [this](uint32_t p, uint32_t q) { return p < run_start(q); });
    --it;
    return *it;
  }

  // General run lookup returning ZIGZAG_NO_RUN when `cell` is absent at `position`.
  uint32_t run_at(uint64_t cell, uint32_t position) const {
    const auto first = cell_runs.begin() + cell_offset[cell];
    const auto last = cell_runs.begin() + cell_offset[cell + 1U];
    auto it = std::upper_bound(
        first, last, position,
        [this](uint32_t p, uint32_t q) { return p < run_start(q); });
    if (it == first)
      return ZIGZAG_NO_RUN;
    --it;
    return run_end(*it) >= position ? *it : ZIGZAG_NO_RUN;
  }
};

ZigzagRunTable build_zigzag_runs(const ZigzagMasks &masks, bool tconstruction,
                                 bool union_connect, uint8_t max_cell_dim = 3,
                                 cubicalripser::Interrupt *interrupt = nullptr,
                                 int num_threads = 0);
