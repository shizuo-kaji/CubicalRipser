/* SPDX-License-Identifier: LGPL-3.0-or-later
 * This file is part of CubicalRipser.
 * See LICENSE and COPYING in the project root for full license terms.
 */
/* Presence runs of cubical cells along a zigzag of mask frames. */

#include "zigzag_runs.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#if defined(_MSC_VER) && !defined(__clang__) && (defined(_M_X64) || defined(_M_ARM64))
#include <intrin.h>
#endif

#include "parallel.h"

namespace {

// Ranks of the up-down filtration (2 * runs + 1 cells) must fit in uint32_t.
constexpr size_t kMaxRuns = 0x7fffffffU;
// Cap time-history word buffer at 32 MiB (4M uint64_t words) and histogram
// workspace at 8 MiB (1M uint64_t words total across start_hist and end_hist).
constexpr size_t kMaxTimeHistoryWords = size_t{4} << 20;
constexpr size_t kMaxHistogramWordsTotal = size_t{1} << 20;
constexpr uint32_t kMaxTimeWordFrames = 16384U;

inline unsigned ctz64(uint64_t x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  return static_cast<unsigned>(__builtin_ctzll(x));
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_ARM64))
  unsigned long idx = 0;
  _BitScanForward64(&idx, x);
  return static_cast<unsigned>(idx);
#else
  unsigned idx = 0;
  while ((x & 1ULL) == 0ULL) {
    x >>= 1U;
    ++idx;
  }
  return idx;
#endif
}

inline unsigned popcount64(uint64_t x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  return static_cast<unsigned>(__builtin_popcountll(x));
#else
  x = x - ((x >> 1U) & 0x5555555555555555ULL);
  x = (x & 0x3333333333333333ULL) + ((x >> 2U) & 0x3333333333333333ULL);
  return static_cast<unsigned>(
      (((x + (x >> 4U)) & 0x0F0F0F0F0F0F0F0FULL) * 0x0101010101010101ULL) >>
      56U);
#endif
}

inline uint32_t start_position_of_frame(uint32_t a, bool union_connect) noexcept {
  return 2U * a - ((union_connect && a > 0U) ? 1U : 0U);
}

inline uint32_t end_position_of_frame(uint32_t b, uint32_t frames,
                                      bool union_connect) noexcept {
  return 2U * b + ((union_connect && b + 1U < frames) ? 1U : 0U);
}

void allocate_run_storage(ZigzagRunTable &table, size_t total_runs,
                          bool need_deletion_index, size_t total_facet_runs) {
  table.num_runs_ = static_cast<uint32_t>(total_runs);
  if (table.narrow_cell_)
    table.cell32.resize(total_runs);
  else
    table.cell64.resize(total_runs);
  if (table.narrow_pos_) {
    table.start16.resize(total_runs);
    table.end16.resize(total_runs);
  } else {
    table.start32.resize(total_runs);
    table.end32.resize(total_runs);
  }
  if (need_deletion_index)
    table.deletion.resize(total_runs);
  table.deletion_order.resize(total_runs);
  table.cell_runs.resize(total_facet_runs);
}

inline void write_run_entry(ZigzagRunTable &table, uint32_t r, uint64_t cell,
                            uint32_t start_pos, uint32_t end_pos, uint32_t del,
                            bool need_deletion_index) noexcept {
  if (table.narrow_cell_)
    table.cell32[r] = static_cast<uint32_t>(cell);
  else
    table.cell64[r] = cell;
  if (table.narrow_pos_) {
    table.start16[r] = static_cast<uint16_t>(start_pos);
    table.end16[r] = static_cast<uint16_t>(end_pos);
  } else {
    table.start32[r] = start_pos;
    table.end32[r] = end_pos;
  }
  if (need_deletion_index)
    table.deletion[r] = del;
  table.deletion_order[del] = r;
}

void init_dim_index_tables(ZigzagRunTable &table, size_t num_positions) {
  table.num_positions_ = num_positions;
  table.sparse_pos_ = (num_positions > ZigzagRunTable::kMaxDensePositions);
  for (uint8_t d = 0; d < 4U; ++d) {
    table.dim_count[d] = 0U;
    table.add_spans[d].clear();
    table.del_spans[d].clear();
    if (!table.sparse_pos_ && d <= table.grid.max_cell_dim) {
      table.add_dim_run_begin[d].assign(num_positions, 0U);
      table.add_dim_dense_base[d].assign(num_positions + 1U, 0U);
      table.del_dim_order_begin[d].assign(num_positions, 0U);
      table.del_dim_dense_base[d].assign(num_positions + 1U, 0U);
    } else {
      table.add_dim_run_begin[d].clear();
      table.add_dim_dense_base[d].clear();
      table.del_dim_order_begin[d].clear();
      table.del_dim_dense_base[d].clear();
    }
  }
}

inline void record_add_span(ZigzagRunTable &table, uint8_t d, uint32_t pos,
                            uint32_t begin, uint32_t count) {
  if (count == 0U)
    return;
  if (!table.sparse_pos_) {
    table.add_dim_run_begin[d][pos] = begin;
    table.add_dim_dense_base[d][pos + 1U] += count;
  } else {
    table.add_spans[d].push_back({pos, begin, table.dim_count[d], count});
    table.dim_count[d] += count;
  }
}

inline void record_del_span(ZigzagRunTable &table, uint8_t d, uint32_t pos,
                            uint32_t begin, uint32_t count) {
  if (count == 0U)
    return;
  if (!table.sparse_pos_) {
    table.del_dim_order_begin[d][pos] = begin;
    table.del_dim_dense_base[d][pos + 1U] += count;
  } else {
    table.del_spans[d].push_back({pos, begin, table.dim_count[d], count});
  }
}

void finalize_dim_index_tables(ZigzagRunTable &table) {
  if (!table.sparse_pos_) {
    for (uint8_t d = 0; d <= table.grid.max_cell_dim; ++d) {
      for (size_t p = 0; p < table.num_positions_; ++p) {
        table.add_dim_dense_base[d][p + 1U] += table.add_dim_dense_base[d][p];
        table.del_dim_dense_base[d][p + 1U] += table.del_dim_dense_base[d][p];
      }
      table.dim_count[d] = table.add_dim_dense_base[d][table.num_positions_];
    }
    return;
  }
  for (uint8_t d = 0; d <= table.grid.max_cell_dim; ++d) {
    uint32_t del_acc = 0U;
    for (ZigzagDimSpan &s : table.del_spans[d]) {
      s.dense_base = del_acc;
      del_acc += s.count;
    }
  }
}

// Dilate a 1-bit-per-anchor bitmap in place by {0, +step} bits.
void dilate_plus_stride(std::vector<uint64_t> &bits, uint64_t total_bits,
                        uint64_t step) {
  if (step == 0ULL || total_bits <= step || bits.empty())
    return;
  const size_t word_shift = static_cast<size_t>(step >> 6U);
  const unsigned bit_shift = static_cast<unsigned>(step & 63U);
  for (size_t dst_w = bits.size(); dst_w-- > word_shift;) {
    const size_t src_w = dst_w - word_shift;
    uint64_t shifted =
        (bit_shift == 0U) ? bits[src_w] : (bits[src_w] << bit_shift);
    if (bit_shift != 0U && src_w > 0U)
      shifted |= (bits[src_w - 1U] >> (64U - bit_shift));
    bits[dst_w] |= shifted;
  }
  const unsigned tail_bits = static_cast<unsigned>(total_bits & 63ULL);
  if (tail_bits != 0U)
    bits.back() &= (uint64_t{1} << tail_bits) - 1ULL;
}

// Compute one 64-frame history word for cell (lin, x0, x1, x2, axes) from the
// vertex (V) or top-cell (T) history table `hist`.
template <bool SingleWord>
inline uint64_t compute_cell_word(const uint64_t *hist, size_t words_per_anchor,
                                  const ZigzagCellGrid &grid, bool tconstruction,
                                  uint8_t full_axes, uint8_t axes, uint64_t lin,
                                  const uint32_t x[3], size_t kw) noexcept {
  auto at = [&](uint64_t idx) noexcept -> uint64_t {
    return SingleWord ? hist[idx] : hist[idx * words_per_anchor + kw];
  };

  if (!tconstruction) {
    if (axes == 0U)
      return at(lin);
    int sp[3];
    int k = 0;
    for (int a = 0; a < grid.dim; ++a) {
      if ((axes & (1U << a)) != 0U) {
        if (x[a] + 1U >= grid.extent[a])
          return 0ULL;
        sp[k++] = a;
      }
    }
    const uint64_t s0 = grid.stride[sp[0]];
    if (k == 1)
      return at(lin) & at(lin + s0);
    const uint64_t s1 = grid.stride[sp[1]];
    if (k == 2)
      return at(lin) & at(lin + s0) & at(lin + s1) & at(lin + s0 + s1);
    const uint64_t s2 = grid.stride[sp[2]];
    return at(lin) & at(lin + s0) & at(lin + s1) & at(lin + s0 + s1) &
           at(lin + s2) & at(lin + s0 + s2) & at(lin + s1 + s2) &
           at(lin + s0 + s1 + s2);
  }

  const uint8_t missing = static_cast<uint8_t>(full_axes ^ axes);
  if (missing == 0U)
    return at(lin);
  int mp[3];
  int k = 0;
  for (int b = 0; b < grid.dim; ++b) {
    if ((missing & (1U << b)) != 0U)
      mp[k++] = b;
  }
  const int b0 = mp[0];
  const uint64_t s0 = grid.stride[b0];
  uint64_t w = at(lin);
  if (x[b0] > 0U)
    w |= at(lin - s0);
  if (k == 1)
    return w;
  const int b1 = mp[1];
  const uint64_t s1 = grid.stride[b1];
  if (x[b1] > 0U) {
    w |= at(lin - s1);
    if (x[b0] > 0U)
      w |= at(lin - s0 - s1);
  }
  if (k == 2)
    return w;
  const int b2 = mp[2];
  const uint64_t s2 = grid.stride[b2];
  if (x[b2] > 0U) {
    w |= at(lin - s2);
    if (x[b0] > 0U)
      w |= at(lin - s0 - s2);
    if (x[b1] > 0U) {
      w |= at(lin - s1 - s2);
      if (x[b0] > 0U)
        w |= at(lin - s0 - s1 - s2);
    }
  }
  return w;
}

template <bool SingleWord>
void build_from_time_words(ZigzagRunTable &table, const ZigzagMasks &masks,
                           bool tconstruction, bool union_connect,
                           const std::vector<uint8_t> &up_types,
                           const std::vector<uint8_t> &down_types,
                           const uint8_t up_to_down[8],
                           size_t words_per_anchor,
                           cubicalripser::Interrupt *interrupt,
                           int num_threads) {
  const ZigzagCellGrid &grid = table.grid;
  const uint32_t frames = masks.frames;
  const size_t num_positions = 2 * static_cast<size_t>(frames) - 1U;
  const uint8_t active_types = grid.active_types;
  const uint8_t facet_types = grid.facet_types;
  const uint8_t full_axes = static_cast<uint8_t>((1U << grid.dim) - 1U);
  const bool need_deletion_index = (grid.max_cell_dim >= 2U);

  init_dim_index_tables(table, num_positions);

  const uint64_t anchors = grid.anchors;
  const size_t total_hist_words =
      static_cast<size_t>(anchors) * words_per_anchor;
  std::vector<uint64_t> base_hist(total_hist_words, 0ULL);

  const uint64_t rows_yz =
      static_cast<uint64_t>(grid.extent[1]) * grid.extent[2];
  const unsigned load_workers = cubicalripser::worker_count(
      num_threads, static_cast<size_t>(anchors) * frames, size_t{1} << 15);

  // Load input mask stack into per-anchor 64-frame bit-words in parallel.
  cubicalripser::parallel_blocks(
      static_cast<size_t>(rows_yz), load_workers,
      [&](unsigned, size_t r0, size_t r1) {
        const uint32_t ext0 = grid.extent[0];
        const uint32_t ext1 = grid.extent[1];
        const uint32_t valid0 = tconstruction ? masks.shape[0] : ext0;
        const int64_t ms0 = masks.stride[0];
        const int64_t ms1 = masks.stride[1];
        const int64_t ms2 = masks.stride[2];
        const int64_t mfs = masks.frame_stride;

        for (size_t row = r0; row < r1; ++row) {
          if (((row - r0) & 0x3fU) == 0U)
            cubicalripser::check_interrupt(interrupt);
          const uint32_t x1 = static_cast<uint32_t>(row % ext1);
          const uint32_t x2 = static_cast<uint32_t>(row / ext1);
          if (tconstruction &&
              (x1 >= masks.shape[1] || x2 >= masks.shape[2])) {
            continue;
          }
          const uint64_t lin_base = static_cast<uint64_t>(row) * ext0;
          const int64_t spatial_yz =
              static_cast<int64_t>(x1) * ms1 + static_cast<int64_t>(x2) * ms2;

          for (size_t kw = 0; kw < words_per_anchor; ++kw) {
            const uint32_t f_begin = static_cast<uint32_t>(kw * 64U);
            const uint32_t f_count = std::min<uint32_t>(64U, frames - f_begin);
            for (uint32_t bit = 0; bit < f_count; ++bit) {
              const uint8_t *fptr =
                  masks.data +
                  static_cast<int64_t>(f_begin + bit) * mfs + spatial_yz;
              const uint64_t mask_bit = uint64_t{1} << bit;
              if (ms0 == 1) {
                for (uint32_t x0 = 0; x0 < valid0; ++x0) {
                  if (fptr[x0] != 0U) {
                    if constexpr (SingleWord)
                      base_hist[lin_base + x0] |= mask_bit;
                    else
                      base_hist[(lin_base + x0) * words_per_anchor + kw] |=
                          mask_bit;
                  }
                }
              } else {
                for (uint32_t x0 = 0; x0 < valid0; ++x0) {
                  if (fptr[static_cast<int64_t>(x0) * ms0] != 0U) {
                    if constexpr (SingleWord)
                      base_hist[lin_base + x0] |= mask_bit;
                    else
                      base_hist[(lin_base + x0) * words_per_anchor + kw] |=
                          mask_bit;
                  }
                }
              }
            }
          }
        }
      },
      interrupt);

  const unsigned last_word_bits =
      ((frames & 63U) != 0U) ? (frames & 63U) : 64U;
  const uint64_t last_word_mask =
      (last_word_bits == 64U) ? ~uint64_t{0}
                              : ((uint64_t{1} << last_word_bits) - 1ULL);

  // Build a 1-bit-per-anchor active bitmap so sparse grids skip 64 empty
  // anchors at a time in both passes (for T, dilated by +1 along each axis).
  const size_t anchor_words = static_cast<size_t>((anchors + 63ULL) / 64ULL);
  std::vector<uint64_t> active_anchors(anchor_words, 0ULL);
  bool any_active_anchor = false;
  {
    const unsigned mask_workers = cubicalripser::worker_count(
        num_threads, total_hist_words, size_t{1} << 15);
    std::vector<uint8_t> worker_any(mask_workers, 0U);
    cubicalripser::parallel_blocks(
        anchor_words, mask_workers,
        [&](unsigned worker, size_t aw0, size_t aw1) {
          uint64_t local_or = 0ULL;
          for (size_t aw = aw0; aw < aw1; ++aw) {
            const uint64_t base_lin = static_cast<uint64_t>(aw) * 64ULL;
            const unsigned lim = static_cast<unsigned>(
                std::min<uint64_t>(64ULL, anchors - base_lin));
            uint64_t word_bits = 0ULL;
            if constexpr (SingleWord) {
              for (unsigned b = 0; b < lim; ++b) {
                if ((base_hist[base_lin + b] & last_word_mask) != 0ULL)
                  word_bits |= (uint64_t{1} << b);
              }
            } else {
              for (unsigned b = 0; b < lim; ++b) {
                const uint64_t *p =
                    base_hist.data() + (base_lin + b) * words_per_anchor;
                uint64_t acc = 0ULL;
                for (size_t kw = 0; kw + 1U < words_per_anchor; ++kw)
                  acc |= p[kw];
                acc |= (p[words_per_anchor - 1U] & last_word_mask);
                if (acc != 0ULL)
                  word_bits |= (uint64_t{1} << b);
              }
            }
            active_anchors[aw] = word_bits;
            local_or |= word_bits;
          }
          worker_any[worker] = (local_or != 0ULL) ? 1U : 0U;
        },
        interrupt);
    for (uint8_t flag : worker_any)
      any_active_anchor |= (flag != 0U);
  }
  if (!any_active_anchor) {
    table.cell_offset.assign(
        static_cast<size_t>(facet_types) * static_cast<size_t>(anchors) + 1U,
        0U);
    finalize_dim_index_tables(table);
    return;
  }
  if (tconstruction) {
    for (int b = 0; b < grid.dim; ++b)
      dilate_plus_stride(active_anchors, anchors, grid.stride[b]);
  }

  // Partition anchor words into deterministic contiguous blocks, bounding the
  // histogram workspace by kMaxHistogramWordsTotal (8 MiB total).
  const unsigned run_workers = cubicalripser::worker_count(
      num_threads,
      static_cast<size_t>(anchors) * active_types * words_per_anchor,
      size_t{1} << 14);
  const size_t words_per_block_hist =
      2U * static_cast<size_t>(frames) * static_cast<size_t>(active_types);
  const size_t max_budget_blocks = std::max<size_t>(
      1U, kMaxHistogramWordsTotal / std::max<size_t>(1U, words_per_block_hist));
  const size_t desired_blocks =
      (run_workers <= 1U) ? 1U : static_cast<size_t>(run_workers) * 4U;
  const size_t num_blocks =
      std::min({anchor_words, desired_blocks, max_budget_blocks});
  const size_t aw_per_block =
      (anchor_words + num_blocks - 1U) / num_blocks;

  const size_t facet_cell_count =
      static_cast<size_t>(facet_types) * static_cast<size_t>(anchors);
  table.cell_offset.assign(facet_cell_count + 1U, 0U);

  const size_t hist_stride_slot = num_blocks;
  const size_t hist_stride_frame =
      static_cast<size_t>(active_types) * num_blocks;
  std::vector<uint64_t> start_hist(
      static_cast<size_t>(frames) * hist_stride_frame, 0ULL);
  std::vector<uint64_t> end_hist(
      static_cast<size_t>(frames) * hist_stride_frame, 0ULL);

  // Pass 1: count starts, ends, and per-facet-cell CSR degrees across active
  // anchors only.
  cubicalripser::parallel_blocks(
      num_blocks, run_workers,
      [&](unsigned, size_t b0, size_t b1) {
        const uint32_t ext0 = grid.extent[0];
        const uint32_t ext1 = grid.extent[1];
        const uint64_t ext01 = static_cast<uint64_t>(ext0) * ext1;
        for (size_t blk = b0; blk < b1; ++blk) {
          const size_t aw0 = blk * aw_per_block;
          const size_t aw1 = std::min(anchor_words, aw0 + aw_per_block);
          if (aw0 >= aw1)
            continue;

          for (uint8_t u = 0; u < active_types; ++u) {
            const uint8_t axes = up_types[u];
            const uint8_t v = up_to_down[u];
            const bool is_facet = (u < facet_types);
            const uint64_t cell_base = static_cast<uint64_t>(u) * anchors;

            for (size_t aw = aw0; aw < aw1; ++aw) {
              if (((aw - aw0) & 0x3fU) == 0U)
                cubicalripser::check_interrupt(interrupt);
              uint64_t abits = active_anchors[aw];
              while (abits != 0ULL) {
                const uint64_t lin =
                    static_cast<uint64_t>(aw) * 64ULL + ctz64(abits);
                abits &= abits - 1ULL;
                const uint32_t x[3] = {
                    static_cast<uint32_t>(lin % ext0),
                    static_cast<uint32_t>((lin / ext0) % ext1),
                    static_cast<uint32_t>(lin / ext01),
                };

                if constexpr (SingleWord) {
                  const uint64_t w =
                      compute_cell_word<true>(base_hist.data(), 1, grid,
                                              tconstruction, full_axes, axes,
                                              lin, x, 0) &
                      last_word_mask;
                  if (w != 0ULL) {
                    uint64_t starts = w & ~(w << 1U);
                    uint64_t ends = w & ~(w >> 1U);
                    if (is_facet) {
                      table.cell_offset[cell_base + lin + 1U] =
                          popcount64(starts);
                    }
                    while (starts != 0ULL) {
                      const unsigned a = ctz64(starts);
                      const unsigned b = ctz64(ends);
                      starts &= starts - 1ULL;
                      ends &= ends - 1ULL;
                      ++start_hist[static_cast<size_t>(a) * hist_stride_frame +
                                   static_cast<size_t>(u) * hist_stride_slot +
                                   blk];
                      ++end_hist[static_cast<size_t>(b) * hist_stride_frame +
                                 static_cast<size_t>(v) * hist_stride_slot +
                                 blk];
                    }
                  }
                } else {
                  uint32_t cell_run_deg = 0;
                  uint64_t prev_last = 0ULL;
                  uint64_t w_cur = compute_cell_word<false>(
                      base_hist.data(), words_per_anchor, grid, tconstruction,
                      full_axes, axes, lin, x, 0);
                  if (words_per_anchor == 1U)
                    w_cur &= last_word_mask;

                  for (size_t kw = 0; kw < words_per_anchor; ++kw) {
                    uint64_t w_next = 0ULL;
                    if (kw + 1U < words_per_anchor) {
                      w_next = compute_cell_word<false>(
                          base_hist.data(), words_per_anchor, grid,
                          tconstruction, full_axes, axes, lin, x, kw + 1U);
                      if (kw + 2U == words_per_anchor)
                        w_next &= last_word_mask;
                    }
                    const uint64_t next_first = w_next & 1ULL;
                    uint64_t starts = w_cur & ~((w_cur << 1U) | prev_last);
                    uint64_t ends =
                        w_cur & ~((w_cur >> 1U) | (next_first << 63U));
                    while (starts != 0ULL) {
                      const uint32_t a =
                          static_cast<uint32_t>(kw * 64U + ctz64(starts));
                      starts &= starts - 1ULL;
                      ++cell_run_deg;
                      ++start_hist[static_cast<size_t>(a) * hist_stride_frame +
                                   static_cast<size_t>(u) * hist_stride_slot +
                                   blk];
                    }
                    while (ends != 0ULL) {
                      const uint32_t b =
                          static_cast<uint32_t>(kw * 64U + ctz64(ends));
                      ends &= ends - 1ULL;
                      ++end_hist[static_cast<size_t>(b) * hist_stride_frame +
                                 static_cast<size_t>(v) * hist_stride_slot +
                                 blk];
                    }
                    prev_last = w_cur >> 63U;
                    w_cur = w_next;
                  }
                  if (is_facet && cell_run_deg != 0U)
                    table.cell_offset[cell_base + lin + 1U] = cell_run_deg;
                }
              }
            }
          }
        }
      },
      interrupt);

  // Deterministic prefix sums for addition order, deletion order, per-dimension
  // dense/sparse span tables, and CSR cell_offset.
  uint64_t total_runs64 = 0;
  for (uint32_t a = 0; a < frames; ++a) {
    const uint32_t spos = start_position_of_frame(a, union_connect);
    uint64_t dim_begin[4] = {0, 0, 0, 0};
    uint64_t dim_sum[4] = {0, 0, 0, 0};
    bool seen_dim[4] = {false, false, false, false};
    for (uint8_t u = 0; u < active_types; ++u) {
      const uint8_t d = ZigzagCellGrid::type_dim[up_types[u]];
      if (!seen_dim[d]) {
        seen_dim[d] = true;
        dim_begin[d] = total_runs64;
      }
      for (size_t blk = 0; blk < num_blocks; ++blk) {
        uint64_t &entry = start_hist[static_cast<size_t>(a) * hist_stride_frame +
                                     static_cast<size_t>(u) * hist_stride_slot +
                                     blk];
        const uint64_t cnt = entry;
        entry = total_runs64;
        total_runs64 += cnt;
        dim_sum[d] += cnt;
      }
    }
    if (total_runs64 > kMaxRuns)
      throw std::length_error("zigzag: too many cell runs (limit 2^31-1)");
    for (uint8_t d = 0; d <= grid.max_cell_dim; ++d) {
      if (dim_sum[d] != 0ULL) {
        record_add_span(table, d, spos, static_cast<uint32_t>(dim_begin[d]),
                        static_cast<uint32_t>(dim_sum[d]));
      }
    }
  }

  uint64_t total_ends64 = 0;
  for (uint32_t b = 0; b < frames; ++b) {
    const uint32_t epos = end_position_of_frame(b, frames, union_connect);
    uint64_t dim_begin[4] = {0, 0, 0, 0};
    uint64_t dim_sum[4] = {0, 0, 0, 0};
    bool seen_dim[4] = {false, false, false, false};
    for (uint8_t v = 0; v < active_types; ++v) {
      const uint8_t d = ZigzagCellGrid::type_dim[down_types[v]];
      if (!seen_dim[d]) {
        seen_dim[d] = true;
        dim_begin[d] = total_ends64;
      }
      for (size_t blk = 0; blk < num_blocks; ++blk) {
        uint64_t &entry = end_hist[static_cast<size_t>(b) * hist_stride_frame +
                                   static_cast<size_t>(v) * hist_stride_slot +
                                   blk];
        const uint64_t cnt = entry;
        entry = total_ends64;
        total_ends64 += cnt;
        dim_sum[d] += cnt;
      }
    }
    for (uint8_t d = 0; d <= grid.max_cell_dim; ++d) {
      if (dim_sum[d] != 0ULL) {
        record_del_span(table, d, epos, static_cast<uint32_t>(dim_begin[d]),
                        static_cast<uint32_t>(dim_sum[d]));
      }
    }
  }

  finalize_dim_index_tables(table);

  for (size_t c = 0; c < facet_cell_count; ++c)
    table.cell_offset[c + 1U] += table.cell_offset[c];
  const size_t total_facet_runs = table.cell_offset[facet_cell_count];

  allocate_run_storage(table, static_cast<size_t>(total_runs64),
                       need_deletion_index, total_facet_runs);
  if (total_runs64 == 0ULL)
    return;

  // Pass 2: fill disjoint preallocated run ranges and CSR slices across active
  // anchors only.
  cubicalripser::parallel_blocks(
      num_blocks, run_workers,
      [&](unsigned, size_t b0, size_t b1) {
        const uint32_t ext0 = grid.extent[0];
        const uint32_t ext1 = grid.extent[1];
        const uint64_t ext01 = static_cast<uint64_t>(ext0) * ext1;
        std::vector<uint32_t> pending_starts;

        for (size_t blk = b0; blk < b1; ++blk) {
          const size_t aw0 = blk * aw_per_block;
          const size_t aw1 = std::min(anchor_words, aw0 + aw_per_block);
          if (aw0 >= aw1)
            continue;

          for (uint8_t u = 0; u < active_types; ++u) {
            const uint8_t axes = up_types[u];
            const uint8_t v = up_to_down[u];
            const bool is_facet = (u < facet_types);
            const uint64_t cell_base = static_cast<uint64_t>(u) * anchors;

            for (size_t aw = aw0; aw < aw1; ++aw) {
              if (((aw - aw0) & 0x3fU) == 0U)
                cubicalripser::check_interrupt(interrupt);
              uint64_t abits = active_anchors[aw];
              while (abits != 0ULL) {
                const uint64_t lin =
                    static_cast<uint64_t>(aw) * 64ULL + ctz64(abits);
                abits &= abits - 1ULL;
                const uint32_t x[3] = {
                    static_cast<uint32_t>(lin % ext0),
                    static_cast<uint32_t>((lin / ext0) % ext1),
                    static_cast<uint32_t>(lin / ext01),
                };
                const uint64_t cid = cell_base + lin;
                uint32_t csr_pos = is_facet ? table.cell_offset[cid] : 0U;

                if constexpr (SingleWord) {
                  const uint64_t w =
                      compute_cell_word<true>(base_hist.data(), 1, grid,
                                              tconstruction, full_axes, axes,
                                              lin, x, 0) &
                      last_word_mask;
                  if (w != 0ULL) {
                    uint64_t starts = w & ~(w << 1U);
                    uint64_t ends = w & ~(w >> 1U);
                    while (starts != 0ULL) {
                      const uint32_t a = ctz64(starts);
                      const uint32_t b = ctz64(ends);
                      starts &= starts - 1ULL;
                      ends &= ends - 1ULL;
                      const uint32_t r = static_cast<uint32_t>(
                          start_hist[static_cast<size_t>(a) *
                                         hist_stride_frame +
                                     static_cast<size_t>(u) * hist_stride_slot +
                                     blk]++);
                      const uint32_t del = static_cast<uint32_t>(
                          end_hist[static_cast<size_t>(b) * hist_stride_frame +
                                   static_cast<size_t>(v) * hist_stride_slot +
                                   blk]++);
                      write_run_entry(
                          table, r, cid,
                          start_position_of_frame(a, union_connect),
                          end_position_of_frame(b, frames, union_connect), del,
                          need_deletion_index);
                      if (is_facet)
                        table.cell_runs[csr_pos++] = r;
                    }
                  }
                } else {
                  pending_starts.clear();
                  uint64_t prev_last = 0ULL;
                  uint64_t w_cur = compute_cell_word<false>(
                      base_hist.data(), words_per_anchor, grid, tconstruction,
                      full_axes, axes, lin, x, 0);
                  if (words_per_anchor == 1U)
                    w_cur &= last_word_mask;

                  size_t pair_cursor = 0;
                  for (size_t kw = 0; kw < words_per_anchor; ++kw) {
                    uint64_t w_next = 0ULL;
                    if (kw + 1U < words_per_anchor) {
                      w_next = compute_cell_word<false>(
                          base_hist.data(), words_per_anchor, grid,
                          tconstruction, full_axes, axes, lin, x, kw + 1U);
                      if (kw + 2U == words_per_anchor)
                        w_next &= last_word_mask;
                    }
                    const uint64_t next_first = w_next & 1ULL;
                    uint64_t starts = w_cur & ~((w_cur << 1U) | prev_last);
                    uint64_t ends =
                        w_cur & ~((w_cur >> 1U) | (next_first << 63U));
                    while (starts != 0ULL) {
                      pending_starts.push_back(
                          static_cast<uint32_t>(kw * 64U + ctz64(starts)));
                      starts &= starts - 1ULL;
                    }
                    while (ends != 0ULL) {
                      const uint32_t b =
                          static_cast<uint32_t>(kw * 64U + ctz64(ends));
                      ends &= ends - 1ULL;
                      const uint32_t a = pending_starts[pair_cursor++];
                      const uint32_t r = static_cast<uint32_t>(
                          start_hist[static_cast<size_t>(a) *
                                         hist_stride_frame +
                                     static_cast<size_t>(u) * hist_stride_slot +
                                     blk]++);
                      const uint32_t del = static_cast<uint32_t>(
                          end_hist[static_cast<size_t>(b) * hist_stride_frame +
                                   static_cast<size_t>(v) * hist_stride_slot +
                                   blk]++);
                      write_run_entry(
                          table, r, cid,
                          start_position_of_frame(a, union_connect),
                          end_position_of_frame(b, frames, union_connect), del,
                          need_deletion_index);
                      if (is_facet)
                        table.cell_runs[csr_pos++] = r;
                    }
                    prev_last = w_cur >> 63U;
                    w_cur = w_next;
                  }
                }
              }
            }
          }
        }
      },
      interrupt);
}

// Bit-packed spatial frame-streaming builder used when frames > 16,384 or when
// anchors * words_per_anchor exceeds kMaxTimeHistoryWords (32 MiB).  Appends
// directly into the compact SoA table without duplicate run buffers or CSR
// cursor copies, and uses sparse position spans when num_positions > 32,768.
void build_streaming_frames(ZigzagRunTable &table, const ZigzagMasks &masks,
                            bool tconstruction, bool union_connect,
                            const std::vector<uint8_t> &all_up_types,
                            const std::vector<uint8_t> &up_types,
                            const std::vector<uint8_t> &down_types,
                            cubicalripser::Interrupt *interrupt) {
  const ZigzagCellGrid &grid = table.grid;
  const uint32_t frames = masks.frames;
  const size_t num_positions = 2 * static_cast<size_t>(frames) - 1U;
  const uint8_t full_type_count = static_cast<uint8_t>(1U << grid.dim);
  const uint8_t active_types = grid.active_types;
  const uint8_t facet_types = grid.facet_types;
  const bool need_deletion_index = (grid.max_cell_dim >= 2U);

  init_dim_index_tables(table, num_positions);

  const uint64_t anchors = grid.anchors;
  const size_t words_per_type = static_cast<size_t>((anchors + 63ULL) / 64ULL);
  const size_t active_cell_count =
      static_cast<size_t>(active_types) * static_cast<size_t>(anchors);
  const size_t facet_cell_count =
      static_cast<size_t>(facet_types) * static_cast<size_t>(anchors);

  std::vector<uint64_t> scratch_frame(full_type_count * words_per_type, 0ULL);
  std::vector<uint64_t> before(active_types * words_per_type, 0ULL);
  std::vector<uint64_t> now(active_types * words_per_type, 0ULL);
  std::vector<uint32_t> open_run;
  open_run.reserve(std::max(active_cell_count, facet_cell_count + 1U));
  open_run.assign(active_cell_count, 0U);

  size_t poll_rows = 0;
  auto load_bit_frame = [&](uint32_t t) {
    std::fill(scratch_frame.begin(), scratch_frame.end(), 0ULL);
    const uint8_t *frame =
        masks.data + static_cast<int64_t>(t) * masks.frame_stride;
    auto set_bit = [&](uint8_t axes, uint64_t lin) {
      scratch_frame[static_cast<size_t>(axes) * words_per_type + (lin >> 6U)] |=
          (uint64_t{1} << (lin & 63U));
    };
    auto get_bit = [&](uint8_t axes, uint64_t lin) -> bool {
      return ((scratch_frame[static_cast<size_t>(axes) * words_per_type +
                             (lin >> 6U)] >>
               (lin & 63U)) &
              1ULL) != 0ULL;
    };

    if (!tconstruction) {
      uint64_t lin = 0;
      for (uint32_t x2 = 0; x2 < grid.extent[2]; ++x2) {
        for (uint32_t x1 = 0; x1 < grid.extent[1]; ++x1) {
          if ((++poll_rows & 0x3fffU) == 0U)
            cubicalripser::check_interrupt(interrupt);
          const uint8_t *row =
              frame + static_cast<int64_t>(x1) * masks.stride[1] +
              static_cast<int64_t>(x2) * masks.stride[2];
          for (uint32_t x0 = 0; x0 < grid.extent[0]; ++x0, ++lin) {
            if (row[static_cast<int64_t>(x0) * masks.stride[0]] != 0U)
              set_bit(0, lin);
          }
        }
      }
      for (uint8_t axes : up_types) {
        if (axes == 0U)
          continue;
        int a = 2;
        while ((axes & (1U << a)) == 0U)
          --a;
        const uint8_t face_axes = static_cast<uint8_t>(axes ^ (1U << a));
        const uint64_t step = grid.stride[a];
        const uint32_t limit = grid.extent[a] - 1U;
        lin = 0;
        for (uint32_t x2 = 0; x2 < grid.extent[2]; ++x2)
          for (uint32_t x1 = 0; x1 < grid.extent[1]; ++x1)
            for (uint32_t x0 = 0; x0 < grid.extent[0]; ++x0, ++lin) {
              const uint32_t x[3] = {x0, x1, x2};
              if (x[a] < limit && get_bit(face_axes, lin) &&
                  get_bit(face_axes, lin + step))
                set_bit(axes, lin);
            }
      }
    } else {
      const uint8_t full = static_cast<uint8_t>((1U << grid.dim) - 1U);
      uint64_t lin = 0;
      for (uint32_t x2 = 0; x2 < grid.extent[2]; ++x2) {
        for (uint32_t x1 = 0; x1 < grid.extent[1]; ++x1) {
          if ((++poll_rows & 0x3fffU) == 0U)
            cubicalripser::check_interrupt(interrupt);
          for (uint32_t x0 = 0; x0 < grid.extent[0]; ++x0, ++lin) {
            if (x0 < masks.shape[0] && x1 < masks.shape[1] &&
                x2 < masks.shape[2] &&
                frame[static_cast<int64_t>(x0) * masks.stride[0] +
                      static_cast<int64_t>(x1) * masks.stride[1] +
                      static_cast<int64_t>(x2) * masks.stride[2]] != 0U) {
              set_bit(full, lin);
            }
          }
        }
      }
      for (auto it = all_up_types.rbegin(); it != all_up_types.rend(); ++it) {
        const uint8_t axes = *it;
        if (axes == full)
          continue;
        int b = 0;
        while ((axes & (1U << b)) != 0U)
          ++b;
        const uint8_t coface_axes = static_cast<uint8_t>(axes | (1U << b));
        const uint64_t step = grid.stride[b];
        lin = 0;
        for (uint32_t x2 = 0; x2 < grid.extent[2]; ++x2)
          for (uint32_t x1 = 0; x1 < grid.extent[1]; ++x1)
            for (uint32_t x0 = 0; x0 < grid.extent[0]; ++x0, ++lin) {
              const uint32_t x[3] = {x0, x1, x2};
              if (get_bit(coface_axes, lin) ||
                  (x[b] > 0U && get_bit(coface_axes, lin - step)))
                set_bit(axes, lin);
            }
      }
    }
    for (uint8_t u = 0; u < active_types; ++u) {
      std::memcpy(now.data() + static_cast<size_t>(u) * words_per_type,
                  scratch_frame.data() +
                      static_cast<size_t>(up_types[u]) * words_per_type,
                  words_per_type * sizeof(uint64_t));
    }
  };

  auto push_new_run = [&](uint64_t cid, uint32_t position) -> uint32_t {
    if (table.num_runs_ >= kMaxRuns)
      throw std::length_error("zigzag: too many cell runs (limit 2^31-1)");
    const uint32_t r = table.num_runs_++;
    if (table.narrow_cell_)
      table.cell32.push_back(static_cast<uint32_t>(cid));
    else
      table.cell64.push_back(cid);
    if (table.narrow_pos_) {
      table.start16.push_back(static_cast<uint16_t>(position));
      table.end16.push_back(0U);
    } else {
      table.start32.push_back(position);
      table.end32.push_back(0U);
    }
    if (need_deletion_index)
      table.deletion.push_back(0U);
    return r;
  };

  auto open_runs = [&](const std::vector<uint64_t> *was, uint32_t position) {
    uint32_t dim_begin[4] = {0, 0, 0, 0};
    uint32_t dim_added[4] = {0, 0, 0, 0};
    bool seen_dim[4] = {false, false, false, false};
    for (uint8_t u = 0; u < active_types; ++u) {
      const uint8_t d = ZigzagCellGrid::type_dim[up_types[u]];
      if (!seen_dim[d]) {
        seen_dim[d] = true;
        dim_begin[d] = table.num_runs_;
      }
      const uint64_t cell_base = static_cast<uint64_t>(u) * anchors;
      const size_t w_base = static_cast<size_t>(u) * words_per_type;
      for (size_t kw = 0; kw < words_per_type; ++kw) {
        uint64_t bits =
            now[w_base + kw] & (was != nullptr ? ~(*was)[w_base + kw] : ~0ULL);
        while (bits != 0ULL) {
          const uint64_t lin =
              static_cast<uint64_t>(kw * 64U + ctz64(bits));
          bits &= bits - 1ULL;
          if (lin >= anchors)
            break;
          const uint64_t cid = cell_base + lin;
          open_run[cid] = push_new_run(cid, position);
          ++dim_added[d];
        }
      }
    }
    for (uint8_t d = 0; d <= grid.max_cell_dim; ++d)
      record_add_span(table, d, position, dim_begin[d], dim_added[d]);
  };

  auto close_runs = [&](const std::vector<uint64_t> &was,
                        const std::vector<uint64_t> *is, uint32_t position) {
    uint32_t dim_begin[4] = {0, 0, 0, 0};
    uint32_t dim_closed[4] = {0, 0, 0, 0};
    bool seen_dim[4] = {false, false, false, false};
    for (uint8_t axes : down_types) {
      const uint8_t u = grid.axes_to_slot[axes];
      const uint8_t d = ZigzagCellGrid::type_dim[axes];
      if (!seen_dim[d]) {
        seen_dim[d] = true;
        dim_begin[d] = static_cast<uint32_t>(table.deletion_order.size());
      }
      const uint64_t cell_base = static_cast<uint64_t>(u) * anchors;
      const size_t w_base = static_cast<size_t>(u) * words_per_type;
      for (size_t kw = 0; kw < words_per_type; ++kw) {
        uint64_t bits =
            was[w_base + kw] & (is != nullptr ? ~(*is)[w_base + kw] : ~0ULL);
        while (bits != 0ULL) {
          const uint64_t lin =
              static_cast<uint64_t>(kw * 64U + ctz64(bits));
          bits &= bits - 1ULL;
          if (lin >= anchors)
            break;
          const uint32_t r = open_run[cell_base + lin];
          if (table.narrow_pos_)
            table.end16[r] = static_cast<uint16_t>(position);
          else
            table.end32[r] = position;
          const uint32_t del =
              static_cast<uint32_t>(table.deletion_order.size());
          if (need_deletion_index)
            table.deletion[r] = del;
          table.deletion_order.push_back(r);
          ++dim_closed[d];
        }
      }
    }
    for (uint8_t d = 0; d <= grid.max_cell_dim; ++d)
      record_del_span(table, d, position, dim_begin[d], dim_closed[d]);
  };

  load_bit_frame(0);
  open_runs(nullptr, 0);
  for (uint32_t t = 1; t < frames; ++t) {
    if ((t & 0x3fffU) == 0U)
      cubicalripser::check_interrupt(interrupt);
    before.swap(now);
    load_bit_frame(t);
    if (union_connect) {
      open_runs(&before, 2U * t - 1U);
      close_runs(before, &now, 2U * t - 1U);
    } else {
      close_runs(before, &now, 2U * t - 2U);
      open_runs(&before, 2U * t);
    }
  }
  close_runs(now, nullptr, 2U * frames - 2U);
  std::vector<uint64_t>().swap(scratch_frame);
  std::vector<uint64_t>().swap(before);
  std::vector<uint64_t>().swap(now);

  finalize_dim_index_tables(table);

  // Reuse `open_run` in place as `table.cell_offset`, shifting right after
  // filling `table.cell_runs` so no duplicate cursor array is allocated.
  std::vector<uint32_t> &offset = open_run;
  offset.assign(facet_cell_count + 1U, 0U);
  for (uint32_t r = 0; r < table.num_runs_; ++r) {
    const uint64_t cid = table.run_cell(r);
    if (cid < facet_cell_count)
      ++offset[cid + 1U];
  }
  for (size_t c = 0; c < facet_cell_count; ++c)
    offset[c + 1U] += offset[c];
  table.cell_runs.resize(offset[facet_cell_count]);
  for (uint32_t r = 0; r < table.num_runs_; ++r) {
    const uint64_t cid = table.run_cell(r);
    if (cid < facet_cell_count)
      table.cell_runs[offset[cid]++] = r;
  }
  for (size_t c = facet_cell_count; c > 0U; --c)
    offset[c] = offset[c - 1U];
  offset[0] = 0U;
  table.cell_offset = std::move(open_run);
}

} // namespace

ZigzagRunTable build_zigzag_runs(const ZigzagMasks &masks, bool tconstruction,
                                 bool union_connect, uint8_t max_cell_dim,
                                 cubicalripser::Interrupt *interrupt,
                                 int num_threads) {
  ZigzagRunTable table;
  if (masks.frames == 0U || masks.spatial_dim == 0U)
    return table;

  const uint64_t num_positions64 = 2ULL * masks.frames - 1ULL;
  if (num_positions64 >
      static_cast<uint64_t>(std::numeric_limits<size_t>::max() - 1U)) {
    throw std::length_error("zigzag: too many frames");
  }

  ZigzagCellGrid &grid = table.grid;
  grid.dim = masks.spatial_dim;
  grid.max_cell_dim = std::min<uint8_t>(
      std::max<uint8_t>(1U, max_cell_dim), masks.spatial_dim);

  uint64_t stride = 1;
  for (int a = 0; a < 3; ++a) {
    if (a < grid.dim)
      grid.extent[a] = masks.shape[a] + (tconstruction ? 1U : 0U);
    grid.stride[a] = stride;
    if (grid.extent[a] >
        std::numeric_limits<uint64_t>::max() / std::max<uint64_t>(1, stride)) {
      throw std::length_error("zigzag: spatial grid exceeds 64-bit size");
    }
    stride *= grid.extent[a];
  }
  grid.anchors = stride;

  const uint8_t full_type_count = static_cast<uint8_t>(1U << grid.dim);
  std::vector<uint8_t> all_up_types(full_type_count);
  for (uint8_t axes = 0; axes < full_type_count; ++axes)
    all_up_types[axes] = axes;
  std::stable_sort(all_up_types.begin(), all_up_types.end(),
                   [](uint8_t a, uint8_t b) {
                     return ZigzagCellGrid::type_dim[a] <
                            ZigzagCellGrid::type_dim[b];
                   });

  std::fill(std::begin(grid.axes_to_slot), std::end(grid.axes_to_slot), 0xffU);
  std::vector<uint8_t> up_types;
  for (uint8_t axes : all_up_types) {
    if (ZigzagCellGrid::type_dim[axes] <= grid.max_cell_dim) {
      const uint8_t slot = static_cast<uint8_t>(up_types.size());
      grid.slot_to_axes[slot] = axes;
      grid.axes_to_slot[axes] = slot;
      if (ZigzagCellGrid::type_dim[axes] < grid.max_cell_dim)
        grid.facet_types = static_cast<uint8_t>(slot + 1U);
      up_types.push_back(axes);
    }
  }
  grid.active_types = static_cast<uint8_t>(up_types.size());

  std::vector<uint8_t> down_types(up_types);
  std::stable_sort(down_types.begin(), down_types.end(),
                   [](uint8_t a, uint8_t b) {
                     return ZigzagCellGrid::type_dim[a] >
                            ZigzagCellGrid::type_dim[b];
                   });

  uint8_t up_to_down[8]{};
  for (uint8_t v = 0; v < grid.active_types; ++v)
    up_to_down[grid.axes_to_slot[down_types[v]]] = v;

  if (grid.anchors >
      std::numeric_limits<size_t>::max() /
          std::max<size_t>(1, grid.active_types)) {
    throw std::length_error("zigzag: cell table exceeds addressable memory");
  }
  const uint64_t active_cells64 =
      static_cast<uint64_t>(grid.active_types) * grid.anchors;
  table.narrow_cell_ =
      (active_cells64 <= std::numeric_limits<uint32_t>::max());
  table.narrow_pos_ =
      (num_positions64 <= std::numeric_limits<uint16_t>::max());

  const size_t words_per_anchor =
      static_cast<size_t>((static_cast<uint64_t>(masks.frames) + 63ULL) / 64ULL);
  if (masks.frames <= kMaxTimeWordFrames &&
      grid.anchors <= (uint64_t{1} << 28) &&
      words_per_anchor <=
          kMaxTimeHistoryWords /
              std::max<size_t>(1, static_cast<size_t>(grid.anchors))) {
    if (words_per_anchor == 1U) {
      build_from_time_words<true>(table, masks, tconstruction, union_connect,
                                  up_types, down_types, up_to_down, 1U,
                                  interrupt, num_threads);
    } else {
      build_from_time_words<false>(table, masks, tconstruction, union_connect,
                                   up_types, down_types, up_to_down,
                                   words_per_anchor, interrupt, num_threads);
    }
  } else {
    build_streaming_frames(table, masks, tconstruction, union_connect,
                           all_up_types, up_types, down_types, interrupt);
  }
  return table;
}
