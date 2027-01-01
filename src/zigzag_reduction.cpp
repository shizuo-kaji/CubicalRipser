/* SPDX-License-Identifier: LGPL-3.0-or-later
 * This file is part of CubicalRipser.
 * See LICENSE and COPYING in the project root for full license terms.
 */
/* Persistence of the FastZigzag coned filtration over run cells. */

#include "zigzag_reduction.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#if defined(_MSC_VER) && !defined(__clang__) && (defined(_M_X64) || defined(_M_ARM64))
#include <intrin.h>
#endif

#include "prime_field.h"
#include "union_find.h"

namespace {

constexpr uint32_t kNone = std::numeric_limits<uint32_t>::max();
constexpr uint32_t kEmptyTail = std::numeric_limits<uint32_t>::max() - 1U;

inline unsigned highest_bit64(uint64_t x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  return 63U - static_cast<unsigned>(__builtin_clzll(x));
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_ARM64))
  unsigned long idx = 0;
  _BitScanReverse64(&idx, x);
  return static_cast<unsigned>(idx);
#else
  unsigned idx = 0;
  while (x >>= 1U)
    ++idx;
  return idx;
#endif
}

inline unsigned lowest_bit8(uint8_t x) noexcept {
  unsigned a = 0;
  while ((x & (1U << a)) == 0U)
    ++a;
  return a;
}

inline unsigned highest_bit8(uint8_t x) noexcept {
  return (x & 4U) != 0U ? 2U : ((x & 2U) != 0U ? 1U : 0U);
}

// Hierarchical 64-ary bitset supporting O(1) toggle and O(1) maximum query.
class ZigzagBitTree {
public:
  void resize(size_t rows) {
    depth_ = 0;
    size_t words = std::max<size_t>(1, (rows + 63U) / 64U);
    for (;;) {
      level_[depth_++].assign(words, 0ULL);
      if (words == 1U)
        break;
      words = (words + 63U) / 64U;
    }
  }

  void toggle(uint32_t r) noexcept {
    size_t idx = r;
    for (unsigned d = 0; d < depth_; ++d) {
      const size_t w = idx >> 6U;
      const uint64_t mask = uint64_t{1} << (idx & 63U);
      const uint64_t prev = level_[d][w];
      const uint64_t next = prev ^ mask;
      level_[d][w] = next;
      if (prev != 0ULL && next != 0ULL)
        return;
      idx = w;
    }
  }

  uint32_t max() const noexcept {
    if (depth_ == 0 || level_[depth_ - 1][0] == 0ULL)
      return kNone;
    size_t w = 0;
    for (unsigned d = depth_; d-- > 0;)
      w = (w << 6U) + highest_bit64(level_[d][w]);
    return static_cast<uint32_t>(w);
  }

  void clear_active() noexcept {
    for (uint32_t r; (r = max()) != kNone;)
      toggle(r);
  }

private:
  std::vector<uint64_t> level_[6];
  unsigned depth_ = 0;
};

// Lazy 4096-entry coefficient pages for F_p column accumulation.
class PagedCoefs {
public:
  static constexpr uint32_t kPageShift = 12;
  static constexpr uint32_t kPageSize = 1U << kPageShift;
  static constexpr uint32_t kPageMask = kPageSize - 1U;

  void resize(size_t rows) {
    pages_.clear();
    pages_.resize((rows + kPageSize - 1U) >> kPageShift);
  }

  uint32_t &at(uint32_t r) {
    auto &page = pages_[r >> kPageShift];
    if (!page)
      page = std::make_unique<uint32_t[]>(kPageSize);
    return page[r & kPageMask];
  }

  uint32_t get(uint32_t r) const noexcept {
    const auto &page = pages_[r >> kPageShift];
    return page ? page[r & kPageMask] : 0U;
  }

  void zero(uint32_t r) noexcept {
    auto &page = pages_[r >> kPageShift];
    if (page)
      page[r & kPageMask] = 0U;
  }

private:
  std::vector<std::unique_ptr<uint32_t[]>> pages_;
};

// Segmented bump arena storing reduced non-empty column tails as 4-word-aligned
// uint32_t blocks, addressed by 32-bit ((chunk_id << 14) | (offset >> 2))
// handles up to 64 GiB per dimension, with progressive chunk growth from 4 KiB
// to 256 KiB so small inputs do not pay a large initial allocation.
class TailArena {
public:
  static constexpr size_t kMinChunkWords = size_t{1} << 10; // 1,024 words = 4 KiB
  static constexpr size_t kMaxChunkWords = size_t{1} << 16; // 65,536 words = 256 KiB
  static constexpr uint32_t kMaxChunks = (1U << 18U) - 4U;

  uint32_t allocate(size_t words, uint32_t **out_ptr) {
    const size_t aligned = (words + 3U) & ~size_t{3};
    if (aligned > kMaxChunkWords) {
      if (chunks_.size() >= kMaxChunks)
        throw std::length_error("zigzag: reduced column arena overflow");
      const uint32_t cid = static_cast<uint32_t>(chunks_.size());
      chunks_.push_back(std::unique_ptr<uint32_t[]>(new uint32_t[aligned]));
      *out_ptr = chunks_.back().get();
      return cid << 14U;
    }
    if (active_chunk_ == kNone || used_ + aligned > cap_) {
      if (chunks_.size() >= kMaxChunks)
        throw std::length_error("zigzag: reduced column arena overflow");
      const size_t next_cap =
          std::min<size_t>(kMaxChunkWords,
                           std::max<size_t>(aligned, next_chunk_words_));
      next_chunk_words_ = std::min<size_t>(kMaxChunkWords, next_cap * 4U);
      active_chunk_ = static_cast<uint32_t>(chunks_.size());
      chunks_.push_back(std::unique_ptr<uint32_t[]>(new uint32_t[next_cap]));
      used_ = 0;
      cap_ = next_cap;
    }
    const uint32_t handle =
        (active_chunk_ << 14U) | static_cast<uint32_t>(used_ >> 2U);
    *out_ptr = chunks_[active_chunk_].get() + used_;
    used_ += aligned;
    return handle;
  }

  const uint32_t *ptr(uint32_t handle) const noexcept {
    return chunks_[handle >> 14U].get() + ((handle & 0x3fffU) << 2U);
  }

private:
  std::vector<std::unique_ptr<uint32_t[]>> chunks_;
  uint32_t active_chunk_ = kNone;
  size_t used_ = 0;
  size_t cap_ = 0;
  size_t next_chunk_words_ = kMinChunkWords;
};

struct CompactBitset {
  std::vector<uint64_t> words;

  void assign_zero(size_t n) { words.assign((n + 63U) / 64U, 0ULL); }
  bool test(uint32_t i) const noexcept {
    return ((words[i >> 6U] >> (i & 63U)) & 1ULL) != 0ULL;
  }
  void set(uint32_t i) noexcept {
    words[i >> 6U] |= (uint64_t{1} << (i & 63U));
  }
};

// Direct mapper from FastZigzag coned pairs to surviving ZigzagIntervals
// (Dey-Hou, Propositions 19 and 15).
class IntervalEmitter {
public:
  IntervalEmitter(const ZigzagRunTable &table, const ZigzagMasks &masks,
                  bool tconstruction, int top_dim,
                  std::vector<ZigzagInterval> &out)
      : table_(table), masks_(masks), tconstruction_(tconstruction),
        top_dim_(top_dim),
        last_position_(2 * static_cast<int64_t>(masks.frames) - 2),
        out_(out) {}

  void emit(int coned_dim, uint32_t birth_run, bool birth_cone,
            uint32_t death_run, bool death_cone) {
    struct Event {
      uint32_t run;
      bool addition;
    };
    auto position = [&](const Event &e) -> int64_t {
      return e.addition ? static_cast<int64_t>(table_.run_start(e.run))
                        : static_cast<int64_t>(table_.run_end(e.run)) + 1;
    };

    int dim = coned_dim;
    Event creator{birth_run, true};
    Event destroyer{death_run, true};
    if (!birth_cone && !death_cone) {
      // Ordinary: closed-open.
    } else if (!birth_cone) {
      // Extended: closed-closed, or open-open one dimension lower when the
      // deletion precedes the addition in the input zigzag.
      destroyer.addition = false;
      if (position(creator) > position(destroyer)) {
        std::swap(creator, destroyer);
        --dim;
      }
    } else {
      // Relative: open-closed one dimension lower, roles swapped.
      creator = {death_run, false};
      destroyer = {birth_run, false};
      --dim;
    }
    if (dim < 0)
      throw std::logic_error("zigzag: negative interval dimension");
    if (dim > top_dim_)
      return;
    const int64_t birth = position(creator);
    const int64_t death = position(destroyer) - 1;
    if (birth > death)
      return;

    ZigzagInterval interval;
    interval.dim = static_cast<uint8_t>(dim);
    interval.birth = static_cast<uint32_t>(birth);
    interval.death = static_cast<uint32_t>(death);
    anchor_voxel(creator.run, interval.birth_voxel);
    if (death == last_position_) {
      std::fill(interval.death_voxel, interval.death_voxel + 3, int32_t{-1});
    } else {
      anchor_voxel(destroyer.run, interval.death_voxel);
    }
    out_.push_back(interval);
  }

private:
  const ZigzagRunTable &table_;
  const ZigzagMasks &masks_;
  const bool tconstruction_;
  const int top_dim_;
  const int64_t last_position_;
  std::vector<ZigzagInterval> &out_;

  void anchor_voxel(uint32_t run, int32_t voxel[3]) const {
    const ZigzagCellGrid &grid = table_.grid;
    const uint64_t anc = table_.run_anchor(run);
    for (int a = 0; a < 3; ++a) {
      uint32_t x = a < grid.dim ? grid.coord(anc, a) : 0U;
      if (tconstruction_ && x >= masks_.shape[a])
        x = masks_.shape[a] - 1U;
      voxel[a] = static_cast<int32_t>(x);
    }
  }
};

// Dynamic minimum-weight spanning forest of L (grown in reverse deletion
// order), combined with elder-rule connected-component tracking.
//
// Edge weights:
// - In graph-only H_0 (`top_dim == 0`), every edge run `r` has weight `1 + r`.
// - In higher-dimensional cone-triangle reduction (`pair_cone_triangles`),
//   forward-negative (`negative_edge_`) edges are given weight `0` and positive
//   edges `r` are given weight `1 + r`.  Any subpath whose bottleneck weight is
//   `0` consists solely of forward-negative edges and is skipped in one O(log V)
//   climb without traversing its individual edges.
class DynamicMsfForest {
public:
  DynamicMsfForest(uint32_t num_vertices, bool need_msf,
                   cubicalripser::Interrupt *interrupt)
      : dense0_to_v_(num_vertices, kNone), need_msf_(need_msf),
        interrupt_(interrupt) {
    vertex_run_.reserve(num_vertices);
    elder_parent_.reserve(num_vertices);
    if (need_msf_) {
      msf_parent_.reserve(num_vertices);
      msf_weight_.reserve(num_vertices);
      msf_end0_.reserve(num_vertices);
      msf_end1_.reserve(num_vertices);
    }
  }

  void add_vertex(uint32_t dense0, uint32_t run) {
    const uint32_t v = static_cast<uint32_t>(vertex_run_.size());
    dense0_to_v_[dense0] = v;
    vertex_run_.push_back(run);
    elder_parent_.push_back(v);
    if (need_msf_) {
      msf_parent_.push_back(v);
      msf_weight_.push_back(kNone);
      msf_end0_.push_back(kNone);
      msf_end1_.push_back(kNone);
    }
  }

  uint32_t vertex_of_dense0(uint32_t dense0) const noexcept {
    return dense0_to_v_[dense0];
  }

  uint32_t elder_join(uint32_t u, uint32_t w) {
    const uint32_t ru = uf_find(elder_parent_, u);
    const uint32_t rw = uf_find(elder_parent_, w);
    if (ru == rw)
      return kNone;
    const uint32_t older = std::min(ru, rw);
    const uint32_t younger = std::max(ru, rw);
    elder_parent_[younger] = older;
    return vertex_run_[younger];
  }

  // Inserts edge with weight `weight` (`0` for contracted forward-negative
  // edges, `1 + edge_run` otherwise) between (e0, e1).  Returns `kNone` when
  // linking two trees, or the maximum weight dropped from the cycle.
  uint32_t msf_insert(uint32_t e0, uint32_t e1, uint32_t weight) {
    if (weight == 0U && climb(e0, 1U) == climb(e1, 1U))
      return 0U;
    uint32_t u = e0;
    uint32_t v = e1;
    uint32_t w = weight;
    uint32_t orig0 = e0;
    uint32_t orig1 = e1;
    for (;;) {
      u = climb(u, w);
      v = climb(v, w);
      if (u == v)
        return w;
      if (priority(u) > priority(v))
        std::swap(u, v);
      const uint32_t pu = msf_parent_[u];
      const uint32_t tw = msf_weight_[u];
      const uint32_t p0 = msf_end0_[u];
      const uint32_t p1 = msf_end1_[u];
      msf_parent_[u] = v;
      msf_weight_[u] = w;
      msf_end0_[u] = orig0;
      msf_end1_[u] = orig1;
      if (tw == kNone)
        return kNone;
      u = v;
      v = pu;
      w = tw;
      orig0 = p0;
      orig1 = p1;
    }
  }

  // Emits positive (`weight > 0`) edge runs `m = weight - 1` along the MSF path
  // from `src` to `dst`, skipping weight-0 (forward-negative) subpaths in O(log V).
  template <class Emit>
  void path_from_to_positive(uint32_t src, uint32_t dst, Emit &&emit) {
    if (src == dst)
      return;
    stack_.clear();
    stack_.emplace_back(src, dst);
    while (!stack_.empty()) {
      const auto [x, y] = stack_.back();
      stack_.pop_back();
      if (x == y)
        continue;
      const uint32_t bnode = bottleneck_node(x, y);
      const uint32_t w = msf_weight_[bnode];
      if (w == 0U)
        continue; // entire subpath consists of forward-negative edges
      const uint32_t edge_run = w - 1U;
      const uint32_t e0 = msf_end0_[bnode];
      const uint32_t e1 = msf_end1_[bnode];
      if (climb(x, w) == climb(e0, w)) {
        emit(edge_run, false);
        if (e1 != y)
          stack_.emplace_back(e1, y);
        if (x != e0)
          stack_.emplace_back(x, e0);
      } else {
        emit(edge_run, true);
        if (e0 != y)
          stack_.emplace_back(e0, y);
        if (x != e1)
          stack_.emplace_back(x, e1);
      }
    }
  }

private:
  std::vector<uint32_t> dense0_to_v_;
  std::vector<uint32_t> vertex_run_;
  std::vector<uint32_t> elder_parent_;
  std::vector<uint32_t> msf_parent_;
  std::vector<uint32_t> msf_weight_;
  std::vector<uint32_t> msf_end0_;
  std::vector<uint32_t> msf_end1_;
  std::vector<std::pair<uint32_t, uint32_t>> stack_;
  bool need_msf_ = true;
  cubicalripser::Interrupt *interrupt_ = nullptr;
  size_t ops_ = 0;

  static uint64_t priority(uint32_t v) noexcept {
    uint64_t z = static_cast<uint64_t>(v) + 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31U);
  }

  inline void poll() {
    if ((++ops_ & 0x3fffU) == 0U)
      cubicalripser::check_interrupt(interrupt_);
  }

  uint32_t climb(uint32_t u, uint32_t w) {
    while (msf_weight_[u] < w) {
      poll();
      u = msf_parent_[u];
    }
    return u;
  }

  uint32_t bottleneck_node(uint32_t x, uint32_t y) {
    uint32_t best_node = kNone;
    uint32_t best_w = 0;
    while (x != y) {
      poll();
      if (priority(x) > priority(y))
        std::swap(x, y);
      const uint32_t w = msf_weight_[x];
      if (best_node == kNone || w > best_w) {
        best_w = w;
        best_node = x;
      }
      x = msf_parent_[x];
    }
    return best_node;
  }
};

inline bool face_is_negative(unsigned i) noexcept {
  return (((i >> 1U) ^ i) & 1U) == 0U;
}

struct F2Tag {
  static constexpr bool has_coefficients = false;
};

struct FpTag {
  static constexpr bool has_coefficients = true;
};

struct RawEntry {
  uint32_t row;
  uint32_t coef;
};

// Exact 1-skeleton H_0 algorithm for top_dim == 0 (all 1D inputs, and maxdim=0
// in 2D and 3D).
void compute_graph_only_h0(const ZigzagRunTable &table, uint32_t frames,
                           cubicalripser::Interrupt *interrupt,
                           IntervalEmitter &emitter) {
  const uint32_t r0_count = table.dim_count[0];
  if (r0_count == 0U)
    return;

  // 1. Forward H_0 union-find over cone vertex 0 and vertex dense ids 1..R_0.
  {
    std::vector<uint32_t> parent(static_cast<size_t>(r0_count) + 1U);
    std::iota(parent.begin(), parent.end(), 0U);
    auto join = [&](uint32_t a, uint32_t b, uint32_t death_run,
                    bool death_cone) {
      const uint32_t ra = uf_find(parent, a);
      const uint32_t rb = uf_find(parent, b);
      if (ra == rb)
        return;
      const uint32_t younger = std::max(ra, rb);
      parent[younger] = std::min(ra, rb);
      const uint32_t birth_run = table.run_from_add_dense(0, younger - 1U);
      emitter.emit(0, birth_run, false, death_run, death_cone);
    };

    size_t step = 0;
    table.for_each_add_span(
        1, [&](uint32_t begin1, uint32_t /*dense0*/, uint32_t count1) {
          for (uint32_t i = 0; i < count1; ++i) {
            if ((step++ & 0xfffU) == 0U)
              cubicalripser::check_interrupt(interrupt);
            const uint32_t r = begin1 + i;
            uint32_t ends[2];
            int ei = 0;
            table.for_each_face_run(r, [&](uint32_t q) { ends[ei++] = q; });
            join(1U + table.add_dense_id(0, ends[0]),
                 1U + table.add_dense_id(0, ends[1]), r, false);
          }
        });

    table.for_each_del_span_rev(
        0, [&](uint32_t begin0, uint32_t /*del_dense_end*/, uint32_t count0) {
          for (uint32_t k = begin0 + count0; k-- > begin0;) {
            if ((step++ & 0xfffU) == 0U)
              cubicalripser::check_interrupt(interrupt);
            const uint32_t r = table.deletion_order[k];
            join(0U, 1U + table.add_dense_id(0, r), r, true);
          }
        });
  }

  // Single-frame inputs cannot have surviving relative (birth = 1 > 0 = death)
  // or open-open extended (start > end + 1) H_0 intervals.
  if (frames <= 1U || table.dim_count[1] == 0U)
    return;

  // 2. Reverse deletion sweep with DynamicMsfForest.
  DynamicMsfForest forest(r0_count, /*need_msf=*/true, interrupt);
  size_t step = 0;
  table.for_each_del_01_pos_rev(
      [&](uint32_t begin0, uint32_t count0) {
        for (uint32_t k = begin0 + count0; k-- > begin0;) {
          if ((step++ & 0xfffU) == 0U)
            cubicalripser::check_interrupt(interrupt);
          const uint32_t r = table.deletion_order[k];
          forest.add_vertex(table.add_dense_id(0, r), r);
        }
      },
      [&](uint32_t begin1, uint32_t /*dense1_end*/, uint32_t count1) {
        for (uint32_t k = begin1 + count1; k-- > begin1;) {
          if ((step++ & 0xfffU) == 0U)
            cubicalripser::check_interrupt(interrupt);
          const uint32_t r = table.deletion_order[k];
          uint32_t ends[2];
          int ei = 0;
          table.for_each_face_run(r, [&](uint32_t q) { ends[ei++] = q; });
          const uint32_t u0 =
              forest.vertex_of_dense0(table.add_dense_id(0, ends[0]));
          const uint32_t u1 =
              forest.vertex_of_dense0(table.add_dense_id(0, ends[1]));
          const uint32_t younger_run = forest.elder_join(u0, u1);
          if (younger_run != kNone) {
            forest.msf_insert(u0, u1, 1U + r);
            emitter.emit(1, younger_run, true, r, true);
          } else {
            const uint32_t dropped = forest.msf_insert(u0, u1, 1U + r) - 1U;
            if (table.run_start(dropped) > table.run_end(r) + 1U)
              emitter.emit(1, dropped, false, r, true);
          }
        }
      });
}

class ConedReducer {
public:
  ConedReducer(const ZigzagRunTable &table, uint32_t frames, bool exhaustive,
               uint32_t modulus, cubicalripser::Interrupt *interrupt,
               IntervalEmitter &emitter)
      : table_(table), grid_(table.grid), frames_(frames),
        exhaustive_(exhaustive), modulus_(modulus), interrupt_(interrupt),
        emitter_(emitter) {}

  void run(int top_dim) {
    pair_components();
    for (int dim = grid_.dim + 1; dim >= 2; --dim) {
      const bool record = (dim <= top_dim + 2);
      const bool is_top = (dim == grid_.dim + 1);
      if (modulus_ != 2U && depends_on_field(dim))
        pair_boundaries<FpTag>(static_cast<uint8_t>(dim), is_top, record);
      else
        pair_boundaries<F2Tag>(static_cast<uint8_t>(dim), is_top, record);
    }
  }

private:
  const ZigzagRunTable &table_;
  const ZigzagCellGrid &grid_;
  const uint32_t frames_;
  const bool exhaustive_;
  const uint32_t modulus_;
  cubicalripser::Interrupt *const interrupt_;
  IntervalEmitter &emitter_;

  CompactBitset negative_edge_;
  uint32_t num_negative_edges_ = 0;
  CompactBitset cleared_base_[4];
  CompactBitset cleared_cone_[4];

  bool depends_on_field(int dim) const noexcept {
    return grid_.dim == 3U && dim <= 3;
  }

  void pair_components() {
    const uint32_t r0_count = table_.dim_count[0];
    const uint32_t r1_count = table_.dim_count[1];
    negative_edge_.assign_zero(r1_count);
    num_negative_edges_ = 0;
    for (int d = 0; d < 4; ++d) {
      cleared_base_[d].assign_zero(table_.dim_count[d]);
      cleared_cone_[d].assign_zero(table_.dim_count[d]);
    }
    if (r0_count == 0U)
      return;

    std::vector<uint32_t> parent(static_cast<size_t>(r0_count) + 1U);
    std::iota(parent.begin(), parent.end(), 0U);
    auto join = [&](uint32_t a, uint32_t b, uint32_t death_run,
                    bool death_cone) -> bool {
      const uint32_t ra = uf_find(parent, a);
      const uint32_t rb = uf_find(parent, b);
      if (ra == rb)
        return false;
      const uint32_t younger = std::max(ra, rb);
      parent[younger] = std::min(ra, rb);
      const uint32_t birth_run = table_.run_from_add_dense(0, younger - 1U);
      emitter_.emit(0, birth_run, false, death_run, death_cone);
      return true;
    };

    size_t step = 0;
    table_.for_each_add_span(
        1, [&](uint32_t begin1, uint32_t dense1_base, uint32_t count1) {
          for (uint32_t i = 0; i < count1; ++i) {
            if ((step++ & 0xfffU) == 0U)
              cubicalripser::check_interrupt(interrupt_);
            const uint32_t r = begin1 + i;
            uint32_t ends[2];
            int ei = 0;
            table_.for_each_face_run(r, [&](uint32_t q) { ends[ei++] = q; });
            if (join(1U + table_.add_dense_id(0, ends[0]),
                     1U + table_.add_dense_id(0, ends[1]), r, false)) {
              negative_edge_.set(dense1_base + i);
              ++num_negative_edges_;
            }
          }
        });

    table_.for_each_del_span_rev(
        0, [&](uint32_t begin0, uint32_t /*del_dense_end*/, uint32_t count0) {
          for (uint32_t k = begin0 + count0; k-- > begin0;) {
            if ((step++ & 0xfffU) == 0U)
              cubicalripser::check_interrupt(interrupt_);
            const uint32_t r = table_.deletion_order[k];
            join(0U, 1U + table_.add_dense_id(0, r), r, true);
          }
        });
  }

  template <class FieldTag> struct DimState {
    explicit DimState(uint32_t mod) : field(mod) {}

    PrimeField field;
    uint8_t dim = 0;
    bool top = false;
    bool record = false;
    bool positive_edges_only = false;
    bool exhaustive = false;

    uint32_t base_rows = 0;
    uint32_t cone_rows = 0;
    uint32_t base_cols = 0;
    uint32_t cone_cols = 0;
    uint32_t claimed_base_rows = 0;

    std::vector<uint32_t> owner;
    std::vector<uint32_t> reduced_col;
    TailArena arena;
    ZigzagBitTree tree;
    PagedCoefs coefs;
    std::vector<uint32_t> tail_rows;
    std::vector<uint32_t> tail_coefs;
  };

  template <class FieldTag>
  inline void toggle_or_add(DimState<FieldTag> &st, uint32_t row,
                            uint32_t delta) {
    if constexpr (!FieldTag::has_coefficients) {
      (void)delta;
      st.tree.toggle(row);
    } else {
      uint32_t &c = st.coefs.at(row);
      if (c == 0U) {
        c = delta;
        st.tree.toggle(row);
      } else {
        c = st.field.add(c, delta);
        if (c == 0U)
          st.tree.toggle(row);
      }
    }
  }

  template <class FieldTag>
  unsigned raw_boundary(const DimState<FieldTag> &st, uint32_t col_id,
                        RawEntry out[8]) const {
    unsigned len = 0;
    if (col_id < st.base_cols) {
      const uint32_t r = table_.run_from_add_dense(st.dim, col_id);
      unsigned fi = 0;
      table_.for_each_face_run(r, [&](uint32_t q) {
        const bool neg = face_is_negative(fi++);
        const uint32_t row = table_.add_dense_id(st.dim - 1U, q);
        if (st.positive_edges_only && negative_edge_.test(row))
          return;
        const uint32_t coef =
            FieldTag::has_coefficients ? (neg ? st.field.minus_one() : 1U) : 1U;
        out[len++] = {row, coef};
      });
      return len;
    }

    const uint32_t del_dense =
        st.cone_cols - 1U - (col_id - st.base_cols);
    const uint32_t del_k =
        table_.del_index_from_del_dense(st.dim - 1U, del_dense);
    const uint32_t r = table_.deletion_order[del_k];
    out[len++] = {table_.add_dense_id(st.dim - 1U, r), 1U};
    unsigned fi = 0;
    table_.for_each_face_run(r, [&](uint32_t q) {
      const bool neg = !face_is_negative(fi++);
      const uint32_t row =
          st.base_rows +
          (st.cone_rows - 1U - table_.del_dense_id(st.dim - 2U, q));
      const uint32_t coef =
          FieldTag::has_coefficients ? (neg ? st.field.minus_one() : 1U) : 1U;
      out[len++] = {row, coef};
    });
    return len;
  }

  template <class FieldTag>
  void cancel_pivot_with(DimState<FieldTag> &st, uint32_t other_col,
                         uint32_t piv_row, uint32_t entry_coef) {
    st.tree.toggle(piv_row);
    if constexpr (FieldTag::has_coefficients)
      st.coefs.zero(piv_row);

    const uint32_t handle = st.reduced_col[other_col];
    if (handle == kEmptyTail)
      return;
    if (handle != kNone) {
      const uint32_t *buf = st.arena.ptr(handle);
      const uint32_t tail_len = buf[0];
      if constexpr (!FieldTag::has_coefficients) {
        (void)entry_coef;
        for (uint32_t i = 1; i <= tail_len; ++i)
          st.tree.toggle(buf[i]);
      } else {
        const uint32_t p = st.field.modulus();
        const uint32_t factor = p - entry_coef;
        if (factor == 1U) {
          for (uint32_t i = 0; i < tail_len; ++i)
            toggle_or_add<FieldTag>(st, buf[1U + 2U * i], buf[2U + 2U * i]);
        } else if (factor == p - 1U) {
          for (uint32_t i = 0; i < tail_len; ++i)
            toggle_or_add<FieldTag>(st, buf[1U + 2U * i], p - buf[2U + 2U * i]);
        } else {
          const PrimeMultiplier mul(factor, p);
          for (uint32_t i = 0; i < tail_len; ++i)
            toggle_or_add<FieldTag>(st, buf[1U + 2U * i], mul(buf[2U + 2U * i]));
        }
      }
      return;
    }

    RawEntry raw[8];
    const unsigned n_raw = raw_boundary<FieldTag>(st, other_col, raw);
    if constexpr (!FieldTag::has_coefficients) {
      for (unsigned i = 0; i < n_raw; ++i) {
        if (raw[i].row != piv_row)
          st.tree.toggle(raw[i].row);
      }
    } else {
      uint32_t piv_coef = 1U;
      for (unsigned i = 0; i < n_raw; ++i) {
        if (raw[i].row == piv_row) {
          piv_coef = raw[i].coef;
          break;
        }
      }
      const uint32_t factor =
          st.field.mul(st.field.neg(entry_coef), st.field.inv(piv_coef));
      for (unsigned i = 0; i < n_raw; ++i) {
        if (raw[i].row != piv_row) {
          toggle_or_add<FieldTag>(st, raw[i].row,
                                  st.field.mul(raw[i].coef, factor));
        }
      }
    }
  }

  template <class FieldTag>
  void record_pivot(DimState<FieldTag> &st, uint32_t piv_row, uint32_t col_id,
                    uint32_t death_run, bool death_cone) {
    st.owner[piv_row] = col_id;
    uint32_t birth_run = 0;
    bool birth_cone = false;
    if (piv_row < st.base_rows) {
      ++st.claimed_base_rows;
      cleared_base_[st.dim - 1U].set(piv_row);
      if (st.record)
        birth_run = table_.run_from_add_dense(st.dim - 1U, piv_row);
    } else {
      const uint32_t del_dense =
          st.cone_rows - 1U - (piv_row - st.base_rows);
      cleared_cone_[st.dim - 2U].set(del_dense);
      if (st.record) {
        const uint32_t del_k =
            table_.del_index_from_del_dense(st.dim - 2U, del_dense);
        birth_run = table_.deletion_order[del_k];
        birth_cone = true;
      }
    }
    if (st.record)
      emitter_.emit(st.dim - 1, birth_run, birth_cone, death_run, death_cone);
  }

  template <class FieldTag>
  void store_tail(DimState<FieldTag> &st, uint32_t col_id, uint32_t piv_row,
                  uint32_t piv_coef) {
    st.tree.toggle(piv_row);
    if constexpr (FieldTag::has_coefficients)
      st.coefs.zero(piv_row);

    st.tail_rows.clear();
    if constexpr (FieldTag::has_coefficients)
      st.tail_coefs.clear();

    if (!st.exhaustive) {
      for (uint32_t r; (r = st.tree.max()) != kNone;) {
        st.tree.toggle(r);
        st.tail_rows.push_back(r);
        if constexpr (FieldTag::has_coefficients) {
          st.tail_coefs.push_back(st.coefs.get(r));
          st.coefs.zero(r);
        }
      }
    } else {
      for (uint32_t r; (r = st.tree.max()) != kNone;) {
        const uint32_t other = st.owner[r];
        if (other == kNone) {
          st.tree.toggle(r);
          st.tail_rows.push_back(r);
          if constexpr (FieldTag::has_coefficients) {
            st.tail_coefs.push_back(st.coefs.get(r));
            st.coefs.zero(r);
          }
        } else {
          const uint32_t c =
              FieldTag::has_coefficients ? st.coefs.get(r) : 1U;
          cancel_pivot_with<FieldTag>(st, other, r, c);
        }
      }
    }

    const uint32_t tlen = static_cast<uint32_t>(st.tail_rows.size());
    if (tlen == 0U) {
      st.reduced_col[col_id] = kEmptyTail;
      return;
    }

    uint32_t *buf = nullptr;
    if constexpr (!FieldTag::has_coefficients) {
      (void)piv_coef;
      const uint32_t handle = st.arena.allocate(1U + tlen, &buf);
      buf[0] = tlen;
      std::copy(st.tail_rows.begin(), st.tail_rows.end(), buf + 1);
      st.reduced_col[col_id] = handle;
    } else {
      const uint32_t handle = st.arena.allocate(1U + 2U * tlen, &buf);
      buf[0] = tlen;
      const uint32_t p = st.field.modulus();
      const uint32_t inv_piv = (piv_coef == 1U) ? 1U : st.field.inv(piv_coef);
      if (inv_piv == 1U) {
        for (uint32_t i = 0; i < tlen; ++i) {
          buf[1U + 2U * i] = st.tail_rows[i];
          buf[2U + 2U * i] = st.tail_coefs[i];
        }
      } else {
        const PrimeMultiplier mul(inv_piv, p);
        for (uint32_t i = 0; i < tlen; ++i) {
          buf[1U + 2U * i] = st.tail_rows[i];
          buf[2U + 2U * i] = mul(st.tail_coefs[i]);
        }
      }
      st.reduced_col[col_id] = handle;
    }
  }

  template <class FieldTag>
  void reduce_loaded_column(DimState<FieldTag> &st, uint32_t col_id,
                            uint32_t death_run, bool death_cone,
                            bool force_cache) {
    bool cache = force_cache;
    for (uint32_t piv; (piv = st.tree.max()) != kNone;) {
      const uint32_t other = st.owner[piv];
      const uint32_t piv_coef =
          FieldTag::has_coefficients ? st.coefs.get(piv) : 1U;
      if (other == kNone) {
        record_pivot<FieldTag>(st, piv, col_id, death_run, death_cone);
        if (cache) {
          store_tail<FieldTag>(st, col_id, piv, piv_coef);
        } else {
          if constexpr (!FieldTag::has_coefficients) {
            st.tree.clear_active();
          } else {
            for (uint32_t r; (r = st.tree.max()) != kNone;) {
              st.tree.toggle(r);
              st.coefs.zero(r);
            }
          }
        }
        return;
      }
      cancel_pivot_with<FieldTag>(st, other, piv, piv_coef);
      cache = true;
    }
    if (!st.top)
      throw std::logic_error("zigzag: unexpected essential class");
  }

  template <class FieldTag>
  void reduce_base_cell(DimState<FieldTag> &st, uint32_t col_id, uint32_t run) {
    const uint64_t cid = table_.run_cell(run);
    const uint8_t axes = grid_.axes(cid);
    const uint64_t anc = grid_.anchor(cid);
    const uint32_t r_start = table_.run_start(run);
    const unsigned a0 = lowest_bit8(axes);
    const uint64_t best_face_cid =
        grid_.cell_id(static_cast<uint8_t>(axes ^ (1U << a0)),
                      anc + grid_.stride[a0]);
    const uint32_t best_q = table_.face_run_at(best_face_cid, r_start);
    if (table_.run_start(best_q) == r_start) {
      const uint32_t piv_row = table_.add_dense_id(st.dim - 1U, best_q);
      if ((!st.positive_edges_only || !negative_edge_.test(piv_row)) &&
          st.owner[piv_row] == kNone) {
        record_pivot<FieldTag>(st, piv_row, col_id, run, false);
        return;
      }
    }

    RawEntry raw[8];
    unsigned len = 0;
    uint32_t max_row = kNone;
    unsigned fi = 0;
    table_.for_each_face_run(run, [&](uint32_t q) {
      const bool neg = face_is_negative(fi++);
      const uint32_t row = table_.add_dense_id(st.dim - 1U, q);
      if (st.positive_edges_only && negative_edge_.test(row))
        return;
      const uint32_t coef =
          FieldTag::has_coefficients ? (neg ? st.field.minus_one() : 1U) : 1U;
      raw[len++] = {row, coef};
      if (max_row == kNone || row > max_row)
        max_row = row;
    });
    if (max_row == kNone) {
      if (!st.top)
        throw std::logic_error("zigzag: unexpected essential class");
      return;
    }
    if (st.owner[max_row] == kNone) {
      record_pivot<FieldTag>(st, max_row, col_id, run, false);
      return;
    }
    for (unsigned i = 0; i < len; ++i)
      toggle_or_add<FieldTag>(st, raw[i].row, raw[i].coef);
    reduce_loaded_column<FieldTag>(st, col_id, run, false, false);
  }

  template <class FieldTag>
  void reduce_cone_cell(DimState<FieldTag> &st, uint32_t col_id, uint32_t run) {
    const uint64_t cid = table_.run_cell(run);
    const uint8_t axes = grid_.axes(cid);
    const uint64_t anc = grid_.anchor(cid);
    const uint32_t r_start = table_.run_start(run);
    const uint32_t r_end = table_.run_end(run);
    const unsigned amax = highest_bit8(axes);
    const uint64_t best_face_cid =
        grid_.cell_id(static_cast<uint8_t>(axes ^ (1U << amax)), anc);
    const uint32_t best_q = table_.face_run_at(best_face_cid, r_start);
    if (table_.run_end(best_q) == r_end) {
      const uint32_t piv_row =
          st.base_rows +
          (st.cone_rows - 1U - table_.del_dense_id(st.dim - 2U, best_q));
      if (st.owner[piv_row] == kNone) {
        record_pivot<FieldTag>(st, piv_row, col_id, run, true);
        return;
      }
    }

    RawEntry raw[8];
    unsigned len = 0;
    raw[len++] = {table_.add_dense_id(st.dim - 1U, run), 1U};
    uint32_t max_row = raw[0].row;
    unsigned fi = 0;
    table_.for_each_face_run(run, [&](uint32_t q) {
      const bool neg = !face_is_negative(fi++);
      const uint32_t row =
          st.base_rows +
          (st.cone_rows - 1U - table_.del_dense_id(st.dim - 2U, q));
      const uint32_t coef =
          FieldTag::has_coefficients ? (neg ? st.field.minus_one() : 1U) : 1U;
      raw[len++] = {row, coef};
      if (row > max_row)
        max_row = row;
    });
    if (st.owner[max_row] == kNone) {
      record_pivot<FieldTag>(st, max_row, col_id, run, true);
      return;
    }
    for (unsigned i = 0; i < len; ++i)
      toggle_or_add<FieldTag>(st, raw[i].row, raw[i].coef);
    reduce_loaded_column<FieldTag>(st, col_id, run, true, false);
  }

  template <class FieldTag>
  void pair_cone_triangles(DimState<FieldTag> &st) {
    const uint32_t total_positive_edges = st.base_rows - num_negative_edges_;
    const bool need_cycles = (st.claimed_base_rows < total_positive_edges);
    if (!need_cycles && (frames_ <= 1U || !st.record))
      return;

    const uint32_t r0_count = table_.dim_count[0];
    DynamicMsfForest forest(r0_count, need_cycles, interrupt_);
    uint32_t next_cone_col = st.base_cols;
    size_t step = 0;

    table_.for_each_del_01_pos_rev(
        [&](uint32_t begin0, uint32_t count0) {
          for (uint32_t k = begin0 + count0; k-- > begin0;) {
            if ((step++ & 0xfffU) == 0U)
              cubicalripser::check_interrupt(interrupt_);
            const uint32_t r = table_.deletion_order[k];
            forest.add_vertex(table_.add_dense_id(0, r), r);
          }
        },
        [&](uint32_t begin1, uint32_t del_dense1_end, uint32_t count1) {
          for (uint32_t idx = count1; idx-- > 0;) {
            if ((step++ & 0xffU) == 0U)
              cubicalripser::check_interrupt(interrupt_);
            const uint32_t col_id = next_cone_col++;
            const uint32_t del_dense = del_dense1_end - count1 + idx;
            const uint32_t r = table_.deletion_order[begin1 + idx];

            uint32_t ends[2];
            int ei = 0;
            table_.for_each_face_run(r, [&](uint32_t q) { ends[ei++] = q; });
            const uint32_t u0 =
                forest.vertex_of_dense0(table_.add_dense_id(0, ends[0]));
            const uint32_t u1 =
                forest.vertex_of_dense0(table_.add_dense_id(0, ends[1]));

            const uint32_t younger_run = forest.elder_join(u0, u1);
            const bool cleared = cleared_cone_[1].test(del_dense);
            if (!need_cycles) {
              if (younger_run != kNone) {
                if (cleared)
                  throw std::logic_error("zigzag: positive cone triangle joins L");
                if (st.record)
                  emitter_.emit(1, younger_run, true, r, true);
              }
              continue;
            }

            const uint32_t r_row = table_.add_dense_id(1, r);
            const bool r_is_neg = negative_edge_.test(r_row);
            const uint32_t msf_w = r_is_neg ? 0U : (1U + r);

            if (younger_run != kNone) {
              if (cleared)
                throw std::logic_error("zigzag: positive cone triangle joins L");
              forest.msf_insert(u0, u1, msf_w);
              if (st.record)
                emitter_.emit(1, younger_run, true, r, true);
              continue;
            }
            if (cleared) {
              forest.msf_insert(u0, u1, msf_w);
              continue;
            }

            forest.path_from_to_positive(
                u1, u0, [&](uint32_t edge_run, bool negative) {
                  const uint32_t row = table_.add_dense_id(1, edge_run);
                  const uint32_t coef =
                      FieldTag::has_coefficients
                          ? (negative ? st.field.minus_one() : 1U)
                          : 1U;
                  toggle_or_add<FieldTag>(st, row, coef);
                });
            if (!r_is_neg)
              toggle_or_add<FieldTag>(st, r_row, 1U);

            forest.msf_insert(u0, u1, msf_w);
            reduce_loaded_column<FieldTag>(st, col_id, r, true, true);
          }
        });
  }

  template <class FieldTag>
  void pair_boundaries(uint8_t dim, bool top, bool record) {
    DimState<FieldTag> st(modulus_);
    st.dim = dim;
    st.top = top;
    st.record = record;
    st.positive_edges_only = (dim == 2U);
    st.exhaustive = (exhaustive_ && dim == 2U && grid_.dim == 2U);

    st.base_rows = table_.dim_count[dim - 1U];
    st.cone_rows = (dim >= 3U) ? table_.dim_count[dim - 2U] : 0U;
    st.base_cols = (dim <= grid_.dim) ? table_.dim_count[dim] : 0U;
    st.cone_cols = table_.dim_count[dim - 1U];

    const size_t total_rows =
        static_cast<size_t>(st.base_rows) + st.cone_rows;
    const size_t total_cols =
        static_cast<size_t>(st.base_cols) + st.cone_cols;
    if (total_cols == 0U || total_rows == 0U)
      return;

    st.owner.assign(total_rows, kNone);
    st.reduced_col.assign(total_cols, kNone);
    st.tree.resize(total_rows);
    if constexpr (FieldTag::has_coefficients)
      st.coefs.resize(total_rows);

    if (st.base_cols > 0U) {
      uint32_t col_id = 0;
      table_.for_each_add_span(
          dim, [&](uint32_t begin, uint32_t /*dense0*/, uint32_t cnt) {
            for (uint32_t i = 0; i < cnt; ++i, ++col_id) {
              if ((col_id & 0xffU) == 0U)
                cubicalripser::check_interrupt(interrupt_);
              if (!cleared_base_[dim].test(col_id))
                reduce_base_cell<FieldTag>(st, col_id, begin + i);
            }
          });
    }

    if (dim == 2U) {
      pair_cone_triangles<FieldTag>(st);
      return;
    }

    uint32_t col_id = st.base_cols;
    table_.for_each_del_span_rev(
        dim - 1U,
        [&](uint32_t begin, uint32_t del_dense_end, uint32_t cnt) {
          for (uint32_t idx = cnt; idx-- > 0; ++col_id) {
            if ((col_id & 0xffU) == 0U)
              cubicalripser::check_interrupt(interrupt_);
            const uint32_t del_dense = del_dense_end - cnt + idx;
            if (!cleared_cone_[dim - 1U].test(del_dense)) {
              reduce_cone_cell<FieldTag>(st, col_id,
                                         table_.deletion_order[begin + idx]);
            }
          }
        });
  }
};

} // namespace

void reduce_coned_filtration(const ZigzagRunTable &table,
                             const ZigzagMasks &masks, bool tconstruction,
                             int top_dim, bool exhaustive, uint32_t modulus,
                             cubicalripser::Interrupt *interrupt,
                             std::vector<ZigzagInterval> &out_intervals) {
  IntervalEmitter emitter(table, masks, tconstruction, top_dim, out_intervals);
  if (top_dim == 0) {
    compute_graph_only_h0(table, masks.frames, interrupt, emitter);
    return;
  }
  ConedReducer(table, masks.frames, exhaustive, modulus, interrupt, emitter)
      .run(top_dim);
}
