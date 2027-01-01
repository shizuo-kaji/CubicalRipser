// SPDX-License-Identifier: LGPL-3.0-or-later
/* betti_numbers.cpp

This file is part of CubicalRipser
Modified by Shizuo Kaji

Fast exact Betti numbers of binary 1D/2D/3D masks (and 4D masks with at least
one singleton axis) for both V- and T-constructions.
*/

#include "betti_numbers.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_ARM64))
#include <intrin.h>
#endif

#include "parallel.h"

namespace {

using cubicalripser::check_interrupt;
using cubicalripser::parallel_blocks;
using cubicalripser::worker_count;

constexpr size_t kInterruptWords = size_t{1} << 15; // 2M voxels

inline uint32_t popcount64(uint64_t x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  return static_cast<uint32_t>(__builtin_popcountll(x));
#else
  x = x - ((x >> 1) & 0x5555555555555555ULL);
  x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
  return static_cast<uint32_t>(
      (((x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL) * 0x0101010101010101ULL) >> 56);
#endif
}

inline unsigned ctz64(uint64_t x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  return static_cast<unsigned>(__builtin_ctzll(x));
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_ARM64))
  unsigned long idx = 0;
  _BitScanForward64(&idx, x);
  return static_cast<unsigned>(idx);
#else
  unsigned n = 0;
  while ((x & 1ULL) == 0ULL) {
    x >>= 1;
    ++n;
  }
  return n;
#endif
}

#if (defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__) || defined(_MSC_VER)
// Packs 8 contiguous bytes (`byte != 0` -> 1) into the low 8 bits of a uint64_t.
inline uint64_t pack8_nonzero_le(const uint8_t *p) noexcept {
  uint64_t v;
  std::memcpy(&v, p, sizeof(v));
  const uint64_t nz = ((v & 0x7F7F7F7F7F7F7F7FULL) + 0x7F7F7F7F7F7F7F7FULL) | v;
  const uint64_t m = (nz & 0x8080808080808080ULL) >> 7;
  return (m * 0x0102040810204080ULL) >> 56;
}
#endif

// Packs up to 64 strided bytes (`byte != 0` -> 1) into a uint64_t; bits >= len are 0.
inline uint64_t pack_word(const uint8_t *p, size_t len, int64_t sx) noexcept {
  if (sx == 0) {
    if (*p == 0) return 0ULL;
    return (len == 64u) ? ~uint64_t{0} : ((uint64_t{1} << len) - 1ULL);
  }
#if (defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__) || defined(_MSC_VER)
  if (sx == 1) {
    uint64_t word = 0ULL;
    size_t i = 0;
    for (; i + 8u <= len; i += 8u) {
      word |= pack8_nonzero_le(p + i) << i;
    }
    for (; i < len; ++i) {
      if (p[i] != 0) word |= (uint64_t{1} << i);
    }
    return word;
  }
#endif
  uint64_t word = 0ULL;
  for (size_t i = 0; i < len; ++i) {
    if (p[static_cast<std::ptrdiff_t>(i) * static_cast<std::ptrdiff_t>(sx)] != 0) {
      word |= (uint64_t{1} << i);
    }
  }
  return word;
}

void pack_row(const uint8_t *row_ptr, size_t nx, int64_t sx, uint64_t *dst,
              cubicalripser::Interrupt *interrupt) {
  const size_t n_words = (nx + 63u) / 64u;
  if (sx == 0) {
    if (n_words >= kInterruptWords) check_interrupt(interrupt);
    if (*row_ptr == 0) {
      std::fill_n(dst, n_words, 0ULL);
    } else {
      std::fill_n(dst, n_words, ~uint64_t{0});
      const unsigned rem = static_cast<unsigned>(nx & 63u);
      if (rem != 0u) dst[n_words - 1u] = (uint64_t{1} << rem) - 1ULL;
    }
    return;
  }
  for (size_t w = 0; w < n_words; ++w) {
    if (n_words >= kInterruptWords && (w & (kInterruptWords - 1u)) == 0u) {
      check_interrupt(interrupt);
    }
    const size_t x0 = w * 64u;
    const size_t len = std::min<size_t>(64u, nx - x0);
    dst[w] = pack_word(
        row_ptr + static_cast<std::ptrdiff_t>(x0) * static_cast<std::ptrdiff_t>(sx),
        len, sx);
  }
}

struct Run {
  uint32_t s;
  uint32_t e;
  uint32_t label;
};

// Extracts maximal 1-runs `[s, e)` from `words[0 .. n_words - 1]` (where
// trailing bits `>= nx` in `words[n_words - 1]` are already 0).
template <typename EmitFn>
void extract_one_runs(const uint64_t *words, size_t n_words,
                      cubicalripser::Interrupt *interrupt, EmitFn &&emit) {
  size_t w = 0;
  size_t steps = 0;
  uint64_t cur = (n_words > 0u) ? words[0] : 0ULL;
  while (w < n_words) {
    if (n_words >= kInterruptWords && ((++steps) & (kInterruptWords - 1u)) == 0u) {
      check_interrupt(interrupt);
    }
    if (cur == 0ULL) {
      if (++w < n_words) cur = words[w];
      continue;
    }
    const unsigned bit = ctz64(cur);
    const uint32_t s = static_cast<uint32_t>(w * 64u + bit);
    const uint64_t filled = cur | ((uint64_t{1} << bit) - 1ULL);
    if (filled != ~uint64_t{0}) {
      const unsigned end_bit = ctz64(~filled);
      emit(s, static_cast<uint32_t>(w * 64u + end_bit));
      cur &= (~uint64_t{0} << end_bit);
    } else {
      ++w;
      while (w < n_words && words[w] == ~uint64_t{0}) {
        if (n_words >= kInterruptWords && (w & (kInterruptWords - 1u)) == 0u) {
          check_interrupt(interrupt);
        }
        ++w;
      }
      uint32_t e = static_cast<uint32_t>(w * 64u);
      if (w < n_words) {
        cur = words[w];
        if ((cur & 1ULL) != 0ULL) {
          const unsigned end_bit = ctz64(~cur);
          e += end_bit;
          cur &= (~uint64_t{0} << end_bit);
        }
      } else {
        cur = 0ULL;
      }
      emit(s, e);
    }
  }
}

inline uint32_t uf_find_raw(uint32_t *parent, uint32_t x) noexcept {
  while (parent[x] != x) {
    parent[x] = parent[parent[x]];
    x = parent[x];
  }
  return x;
}

inline bool uf_unite_min(uint32_t *parent, uint32_t a, uint32_t b) noexcept {
  uint32_t ra = uf_find_raw(parent, a);
  uint32_t rb = uf_find_raw(parent, b);
  if (ra == rb) return false;
  if (ra < rb) parent[rb] = ra;
  else parent[ra] = rb;
  return true;
}

// Visits every contacting pair `(A[i], B[j])` of maximal runs in O(|A| + |B|).
template <uint32_t Diag, typename OnContact>
void scan_row_contacts(const Run *a, size_t na, const Run *b, size_t nb,
                       OnContact &&on_contact) {
  size_t i = 0, j = 0;
  while (i < na && j < nb) {
    const Run &ra = a[i];
    const Run &rb = b[j];
    if (static_cast<uint64_t>(ra.s) < static_cast<uint64_t>(rb.e) + Diag &&
        static_cast<uint64_t>(rb.s) < static_cast<uint64_t>(ra.e) + Diag) {
      on_contact(ra.label, rb.label);
    }
    if (ra.e <= rb.e) ++i;
    else ++j;
  }
}

inline uint32_t push_new_label(std::vector<uint32_t> &parent) {
  if (parent.size() >= static_cast<size_t>(std::numeric_limits<uint32_t>::max() - 1u)) {
    throw std::length_error("binary mask has too many active component labels");
  }
  const uint32_t id = static_cast<uint32_t>(parent.size());
  parent.push_back(id);
  return id;
}

// Compacts `parent` in place to only the roots referenced in `keep_a` and `keep_b`
// (plus root 0 pinned at 0 when `pin_zero` is true).
uint32_t compact_labels(std::vector<uint32_t> &parent,
                        std::vector<uint32_t> &remap_scratch,
                        std::vector<Run> &keep_a,
                        std::vector<Run> &keep_b,
                        bool pin_zero) {
  constexpr uint32_t kUnmapped = std::numeric_limits<uint32_t>::max();
  remap_scratch.assign(parent.size(), kUnmapped);
  uint32_t next_id = 0u;
  if (pin_zero) {
    remap_scratch[0] = 0u;
    next_id = 1u;
  }
  uint32_t *const par = parent.data();
  auto remap_vec = [&](std::vector<Run> &runs) {
    for (Run &r : runs) {
      const uint32_t root = uf_find_raw(par, r.label);
      uint32_t &dst = remap_scratch[root];
      if (dst == kUnmapped) dst = next_id++;
      r.label = dst;
    }
  };
  remap_vec(keep_a);
  remap_vec(keep_b);
  parent.resize(next_id);
  std::iota(parent.begin(), parent.end(), 0u);
  return next_id;
}

// ---- 1D solver ----

int64_t compute_betti_1d(const uint8_t *base, size_t nx, int64_t sx,
                         int num_threads, cubicalripser::Interrupt *interrupt) {
  const size_t n_words = (nx + 63u) / 64u;
  const unsigned workers = worker_count(num_threads, n_words, size_t{1} << 10);
  std::vector<int64_t> partial(workers, 0);
  parallel_blocks(
      n_words, workers,
      [&](unsigned w_id, size_t wb, size_t we) {
        if (wb >= we) return;
        uint64_t carry = 0ULL;
        if (wb > 0u) {
          const size_t prev_x = wb * 64u - 1u;
          carry = (base[static_cast<std::ptrdiff_t>(prev_x) *
                        static_cast<std::ptrdiff_t>(sx)] != 0)
                      ? 1ULL
                      : 0ULL;
        }
        int64_t cnt = 0;
        for (size_t w = wb; w < we; ++w) {
          if (((w - wb) & (kInterruptWords - 1u)) == 0u) {
            check_interrupt(interrupt);
          }
          const size_t x0 = w * 64u;
          const size_t len = std::min<size_t>(64u, nx - x0);
          const uint64_t word = pack_word(
              base + static_cast<std::ptrdiff_t>(x0) * static_cast<std::ptrdiff_t>(sx),
              len, sx);
          cnt += static_cast<int64_t>(popcount64(word & ~((word << 1) | carry)));
          carry = word >> 63;
        }
        partial[w_id] = cnt;
      },
      interrupt);
  int64_t total = 0;
  for (int64_t v : partial) total += v;
  return total;
}

// ---- 2D solver: foreground run graph gives b0 = R - U, b1 = E - U ----

template <uint32_t Diag>
void compute_betti_2d(const uint8_t *base, size_t ny, int64_t sy,
                      size_t nx, int64_t sx, int degrees, int num_threads,
                      cubicalripser::Interrupt *interrupt, int64_t *out) {
  if (nx > static_cast<size_t>(std::numeric_limits<uint32_t>::max() - 2u)) {
    throw std::length_error("2D binary mask row exceeds 32-bit run bound");
  }
  const size_t n_words = (nx + 63u) / 64u;
  const unsigned raw_workers = worker_count(num_threads, ny * nx, size_t{1} << 16);
  const unsigned n_slabs = static_cast<unsigned>(
      std::min<size_t>(raw_workers, std::max<size_t>(1u, ny)));
  const size_t slab_rows = (ny + n_slabs - 1u) / n_slabs;
  const unsigned active_slabs = static_cast<unsigned>((ny + slab_rows - 1u) / slab_rows);

  struct Slab2D {
    std::vector<Run> first_row;
    std::vector<Run> last_row;
    uint32_t n_roots = 0u;
    int64_t b0 = 0;
    int64_t b1 = 0;
  };
  std::vector<Slab2D> slabs(active_slabs);

  parallel_blocks(
      active_slabs, active_slabs,
      [&](unsigned, size_t sb, size_t se) {
        std::vector<uint64_t> row_words(n_words);
        std::vector<uint32_t> parent;
        std::vector<uint32_t> remap_scratch;
        std::vector<Run> first_runs;
        std::vector<Run> prev_runs;
        std::vector<Run> cur_runs;

        for (size_t si = sb; si < se; ++si) {
          const size_t yb = std::min(ny, si * slab_rows);
          const size_t ye = std::min(ny, yb + slab_rows);
          if (yb >= ye) continue;
          parent.clear();
          first_runs.clear();
          prev_runs.clear();
          int64_t local_b0 = 0;
          int64_t local_b1 = 0;
          size_t words_seen = 0;

          for (size_t y = yb; y < ye; ++y) {
            if (words_seen >= kInterruptWords) {
              check_interrupt(interrupt);
              words_seen = 0;
            }
            words_seen += n_words;
            const uint8_t *rptr =
                base + static_cast<std::ptrdiff_t>(y) * static_cast<std::ptrdiff_t>(sy);
            pack_row(rptr, nx, sx, row_words.data(), interrupt);

            cur_runs.clear();
            extract_one_runs(row_words.data(), n_words, interrupt,
                             [&](uint32_t s, uint32_t e) {
                               const uint32_t id = push_new_label(parent);
                               ++local_b0;
                               cur_runs.push_back({s, e, id});
                             });

            if (y > yb && !prev_runs.empty() && !cur_runs.empty()) {
              uint32_t *const par = parent.data();
              scan_row_contacts<Diag>(
                  prev_runs.data(), prev_runs.size(),
                  cur_runs.data(), cur_runs.size(),
                  [&](uint32_t la, uint32_t lb) {
                    if (uf_unite_min(par, la, lb)) --local_b0;
                    else ++local_b1;
                  });
            }
            if (y == yb && si > 0u) {
              first_runs = cur_runs;
            }
            prev_runs.swap(cur_runs);

            const size_t live_bound = first_runs.size() + prev_runs.size() + 1u;
            if (parent.size() > 65536u && parent.size() > 4u * live_bound) {
              compact_labels(parent, remap_scratch, first_runs, prev_runs, false);
            }
          }

          Slab2D &dst = slabs[si];
          if (active_slabs > 1u) {
            if (si + 1u == active_slabs) prev_runs.clear(); // bottom edge never stitched
            dst.n_roots = compact_labels(parent, remap_scratch, first_runs, prev_runs, false);
            dst.first_row = std::move(first_runs);
            dst.last_row = std::move(prev_runs);
          }
          dst.b0 = local_b0;
          dst.b1 = local_b1;
        }
      },
      interrupt);

  int64_t total_b0 = 0;
  int64_t total_b1 = 0;
  size_t total_roots = 0;
  std::vector<uint32_t> root_off(active_slabs, 0u);
  for (unsigned si = 0; si < active_slabs; ++si) {
    total_b0 += slabs[si].b0;
    total_b1 += slabs[si].b1;
    if (total_roots + slabs[si].n_roots >=
        static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
      throw std::length_error("2D binary mask stitch exceeds 32-bit label bound");
    }
    root_off[si] = static_cast<uint32_t>(total_roots);
    total_roots += slabs[si].n_roots;
  }

  if (active_slabs > 1u && total_roots > 0u) {
    std::vector<uint32_t> g_parent(total_roots);
    std::iota(g_parent.begin(), g_parent.end(), 0u);
    for (unsigned si = 0; si < active_slabs; ++si) {
      const uint32_t off = root_off[si];
      for (Run &r : slabs[si].first_row) r.label += off;
      for (Run &r : slabs[si].last_row) r.label += off;
    }
    uint32_t *const gpar = g_parent.data();
    for (unsigned si = 1u; si < active_slabs; ++si) {
      check_interrupt(interrupt);
      const auto &above = slabs[si - 1u].last_row;
      const auto &below = slabs[si].first_row;
      if (!above.empty() && !below.empty()) {
        scan_row_contacts<Diag>(
            above.data(), above.size(),
            below.data(), below.size(),
            [&](uint32_t la, uint32_t lb) {
              if (uf_unite_min(gpar, la, lb)) --total_b0;
              else ++total_b1;
            });
      }
      std::vector<Run>().swap(slabs[si - 1u].last_row);
      std::vector<Run>().swap(slabs[si].first_row);
    }
  }

  out[0] = total_b0;
  if (degrees >= 2) out[1] = total_b1;
}

// ---- 3D solver: CC(F) + enclosed CC(B) + bitwise Euler characteristic ----

struct PlaneRuns {
  std::vector<Run> runs;
  std::vector<uint32_t> row_off;

  void reset(size_t ny) {
    runs.clear();
    row_off.assign(ny + 1u, 0u);
  }
  const Run *row_begin(size_t y) const noexcept { return runs.data() + row_off[y]; }
  size_t row_size(size_t y) const noexcept { return row_off[y + 1u] - row_off[y]; }
};

template <bool TCon>
int64_t plane_euler_3d(const uint64_t *cur_plane, const uint64_t *prev_plane,
                       size_t ny, size_t n_words,
                       cubicalripser::Interrupt *interrupt) {
  int64_t chi = 0;
  const size_t y_limit = TCon ? (ny + 1u) : ny;
  size_t words_seen = 0;
  for (size_t y = 0; y < y_limit; ++y) {
    if (words_seen >= kInterruptWords) {
      check_interrupt(interrupt);
      words_seen = 0;
    }
    words_seen += n_words;
    const uint64_t *const A = (y < ny && cur_plane) ? (cur_plane + y * n_words) : nullptr;
    const uint64_t *const Y = (y > 0u && cur_plane) ? (cur_plane + (y - 1u) * n_words) : nullptr;
    const uint64_t *const Z = (y < ny && prev_plane) ? (prev_plane + y * n_words) : nullptr;
    const uint64_t *const D = (y > 0u && prev_plane) ? (prev_plane + (y - 1u) * n_words) : nullptr;
    uint64_t ca = 0ULL, cay = 0ULL, caz = 0ULL, cayzd = 0ULL;
    for (size_t w = 0; w < n_words; ++w) {
      if (n_words >= kInterruptWords && (w & (kInterruptWords - 1u)) == 0u) {
        check_interrupt(interrupt);
      }
      const uint64_t aw = A ? A[w] : 0ULL;
      const uint64_t yw = Y ? Y[w] : 0ULL;
      const uint64_t zw = Z ? Z[w] : 0ULL;
      const uint64_t dw = D ? D[w] : 0ULL;
      uint64_t ay, az, ayzd;
      if constexpr (!TCon) {
        ay = aw & yw;
        az = aw & zw;
        ayzd = ay & zw & dw;
      } else {
        ay = aw | yw;
        az = aw | zw;
        ayzd = ay | zw | dw;
      }
      chi += static_cast<int64_t>(popcount64(aw & ~((aw << 1) | ca))) -
             static_cast<int64_t>(popcount64(ay & ~((ay << 1) | cay))) -
             static_cast<int64_t>(popcount64(az & ~((az << 1) | caz))) +
             static_cast<int64_t>(popcount64(ayzd & ~((ayzd << 1) | cayzd)));
      ca = aw >> 63;
      cay = ay >> 63;
      caz = az >> 63;
      cayzd = ayzd >> 63;
    }
  }
  return chi;
}

template <uint32_t Diag>
void merge_plane_row_3d(std::vector<uint32_t> &parent, int64_t &comp_count,
                        const PlaneRuns &cur_p, const PlaneRuns *prev_p,
                        size_t y, size_t ny) {
  const Run *const cur_r = cur_p.row_begin(y);
  const size_t cur_n = cur_p.row_size(y);
  if (cur_n == 0u) return;
  uint32_t *const par = parent.data();
  auto on_hit = [&](uint32_t la, uint32_t lb) {
    if (uf_unite_min(par, la, lb)) --comp_count;
  };
  if (y > 0u) {
    scan_row_contacts<Diag>(cur_p.row_begin(y - 1u), cur_p.row_size(y - 1u),
                            cur_r, cur_n, on_hit);
  }
  if (prev_p != nullptr) {
    if constexpr (Diag == 1u) {
      if (y > 0u) {
        scan_row_contacts<1u>(prev_p->row_begin(y - 1u), prev_p->row_size(y - 1u),
                              cur_r, cur_n, on_hit);
      }
    }
    scan_row_contacts<Diag>(prev_p->row_begin(y), prev_p->row_size(y),
                            cur_r, cur_n, on_hit);
    if constexpr (Diag == 1u) {
      if (y + 1u < ny) {
        scan_row_contacts<1u>(prev_p->row_begin(y + 1u), prev_p->row_size(y + 1u),
                              cur_r, cur_n, on_hit);
      }
    }
  }
}

template <uint32_t Diag>
void stitch_planes_3d(uint32_t *gpar, int64_t &comp_count,
                      const PlaneRuns &above, const PlaneRuns &below,
                      size_t ny, cubicalripser::Interrupt *interrupt) {
  auto on_hit = [&](uint32_t la, uint32_t lb) {
    if (uf_unite_min(gpar, la, lb)) --comp_count;
  };
  for (size_t y = 0; y < ny; ++y) {
    if ((y & 1023u) == 0u) check_interrupt(interrupt);
    const Run *const cur_r = below.row_begin(y);
    const size_t cur_n = below.row_size(y);
    if (cur_n == 0u) continue;
    if constexpr (Diag == 1u) {
      if (y > 0u) {
        scan_row_contacts<1u>(above.row_begin(y - 1u), above.row_size(y - 1u),
                              cur_r, cur_n, on_hit);
      }
    }
    scan_row_contacts<Diag>(above.row_begin(y), above.row_size(y),
                            cur_r, cur_n, on_hit);
    if constexpr (Diag == 1u) {
      if (y + 1u < ny) {
        scan_row_contacts<1u>(above.row_begin(y + 1u), above.row_size(y + 1u),
                              cur_r, cur_n, on_hit);
      }
    }
  }
}

template <bool TCon>
void compute_betti_3d(const uint8_t *base, size_t nz, int64_t sz,
                      size_t ny, int64_t sy, size_t nx, int64_t sx,
                      int degrees, int num_threads,
                      cubicalripser::Interrupt *interrupt, int64_t *out) {
  if (nx > static_cast<size_t>(std::numeric_limits<uint32_t>::max() - 2u)) {
    throw std::length_error("3D binary mask row exceeds 32-bit run bound");
  }
  constexpr uint32_t FgDiag = TCon ? 1u : 0u;
  constexpr uint32_t BgDiag = TCon ? 0u : 1u;
  const bool want_higher = (degrees >= 2);

  const size_t n_words = (nx + 63u) / 64u;
  const unsigned tail_rem = static_cast<unsigned>(nx & 63u);
  const uint64_t tail_mask = (tail_rem == 0u) ? ~uint64_t{0} : ((uint64_t{1} << tail_rem) - 1ULL);

  const unsigned raw_workers = worker_count(num_threads, nz * ny * nx, size_t{1} << 16);
  const unsigned n_slabs = static_cast<unsigned>(
      std::min<size_t>(raw_workers, std::max<size_t>(1u, nz)));
  const size_t slab_planes = (nz + n_slabs - 1u) / n_slabs;
  const unsigned active_slabs = static_cast<unsigned>((nz + slab_planes - 1u) / slab_planes);

  struct Slab3D {
    PlaneRuns first_fg, last_fg;
    PlaneRuns first_bg, last_bg;
    uint32_t n_fg_roots = 0u;
    uint32_t n_bg_roots = 1u; // root 0 = exterior
    int64_t b0 = 0;
    int64_t b2 = 0;
    int64_t chi = 0;
  };
  std::vector<Slab3D> slabs(active_slabs);

  auto pack_plane = [&](size_t z, uint64_t *dst_plane) {
    const uint8_t *const p_z =
        base + static_cast<std::ptrdiff_t>(z) * static_cast<std::ptrdiff_t>(sz);
    size_t words_seen = 0;
    for (size_t y = 0; y < ny; ++y) {
      if (words_seen >= kInterruptWords) {
        check_interrupt(interrupt);
        words_seen = 0;
      }
      words_seen += n_words;
      const uint8_t *const p_zy =
          p_z + static_cast<std::ptrdiff_t>(y) * static_cast<std::ptrdiff_t>(sy);
      pack_row(p_zy, nx, sx, dst_plane + y * n_words, interrupt);
    }
  };

  parallel_blocks(
      active_slabs, active_slabs,
      [&](unsigned, size_t sb, size_t se) {
        std::vector<uint64_t> prev_bits(want_higher ? (ny * n_words) : 0u, 0ULL);
        std::vector<uint64_t> cur_bits(ny * n_words, 0ULL);
        std::vector<uint64_t> bg_row_words(want_higher ? n_words : 0u, 0ULL);

        std::vector<uint32_t> fg_parent, bg_parent, remap_scratch;
        PlaneRuns first_fg, prev_fg, cur_fg;
        PlaneRuns first_bg, prev_bg, cur_bg;

        for (size_t si = sb; si < se; ++si) {
          const size_t zb = std::min(nz, si * slab_planes);
          const size_t ze = std::min(nz, zb + slab_planes);
          if (zb >= ze) continue;

          fg_parent.clear();
          first_fg.runs.clear();
          first_fg.row_off.clear();
          prev_fg.runs.clear();
          prev_fg.row_off.clear();

          bg_parent.assign(want_higher ? 1u : 0u, 0u); // root 0 = exterior
          first_bg.runs.clear();
          first_bg.row_off.clear();
          prev_bg.runs.clear();
          prev_bg.row_off.clear();

          int64_t local_b0 = 0;
          int64_t local_b2 = 0;
          int64_t local_chi = 0;

          if (want_higher) {
            if (zb > 0u) pack_plane(zb - 1u, prev_bits.data());
            else std::fill(prev_bits.begin(), prev_bits.end(), 0ULL);
          }

          for (size_t z = zb; z < ze; ++z) {
            check_interrupt(interrupt);
            pack_plane(z, cur_bits.data());

            if (want_higher) {
              local_chi += plane_euler_3d<TCon>(
                  cur_bits.data(), (z > 0u) ? prev_bits.data() : nullptr,
                  ny, n_words, interrupt);
            }

            cur_fg.reset(ny);
            if (want_higher) cur_bg.reset(ny);

            size_t row_words_seen = 0;
            for (size_t y = 0; y < ny; ++y) {
              if (row_words_seen >= kInterruptWords) {
                check_interrupt(interrupt);
                row_words_seen = 0;
              }
              row_words_seen += n_words;
              const uint64_t *const fw = cur_bits.data() + y * n_words;

              cur_fg.row_off[y] = static_cast<uint32_t>(cur_fg.runs.size());
              extract_one_runs(fw, n_words, interrupt, [&](uint32_t s, uint32_t e) {
                const uint32_t id = push_new_label(fg_parent);
                ++local_b0;
                cur_fg.runs.push_back({s, e, id});
              });
              if (cur_fg.runs.size() >= static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
                throw std::length_error("3D plane foreground runs exceed 32-bit bound");
              }
              cur_fg.row_off[y + 1u] = static_cast<uint32_t>(cur_fg.runs.size());
              merge_plane_row_3d<FgDiag>(
                  fg_parent, local_b0, cur_fg, (z > zb) ? &prev_fg : nullptr, y, ny);

              if (want_higher) {
                for (size_t w = 0; w + 1u < n_words; ++w) {
                  if (n_words >= kInterruptWords && (w & (kInterruptWords - 1u)) == 0u) {
                    check_interrupt(interrupt);
                  }
                  bg_row_words[w] = ~fw[w];
                }
                bg_row_words[n_words - 1u] = (~fw[n_words - 1u]) & tail_mask;

                const bool border_zy =
                    (z == 0u) || (z + 1u == nz) || (y == 0u) || (y + 1u == ny);
                cur_bg.row_off[y] = static_cast<uint32_t>(cur_bg.runs.size());
                extract_one_runs(
                    bg_row_words.data(), n_words, interrupt,
                    [&](uint32_t s, uint32_t e) {
                      uint32_t id = 0u;
                      if (!(border_zy || s == 0u || e == nx)) {
                        id = push_new_label(bg_parent);
                        ++local_b2;
                      }
                      cur_bg.runs.push_back({s, e, id});
                    });
                if (cur_bg.runs.size() >=
                    static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
                  throw std::length_error("3D plane background runs exceed 32-bit bound");
                }
                cur_bg.row_off[y + 1u] = static_cast<uint32_t>(cur_bg.runs.size());
                merge_plane_row_3d<BgDiag>(
                    bg_parent, local_b2, cur_bg, (z > zb) ? &prev_bg : nullptr, y, ny);
              }
            }

            if (z == zb && si > 0u) {
              first_fg = cur_fg;
              if (want_higher) first_bg = cur_bg;
            }
            prev_fg.runs.swap(cur_fg.runs);
            prev_fg.row_off.swap(cur_fg.row_off);
            if (want_higher) {
              prev_bg.runs.swap(cur_bg.runs);
              prev_bg.row_off.swap(cur_bg.row_off);
              prev_bits.swap(cur_bits);
            }

            const size_t fg_live = first_fg.runs.size() + prev_fg.runs.size() + 1u;
            if (fg_parent.size() > 65536u && fg_parent.size() > 4u * fg_live) {
              compact_labels(fg_parent, remap_scratch, first_fg.runs, prev_fg.runs, false);
            }
            if (want_higher) {
              const size_t bg_live = first_bg.runs.size() + prev_bg.runs.size() + 2u;
              if (bg_parent.size() > 65536u && bg_parent.size() > 4u * bg_live) {
                compact_labels(bg_parent, remap_scratch, first_bg.runs, prev_bg.runs, true);
              }
            }
          }

          // Closing upper boundary plane z = nz under T-construction.
          if (TCon && want_higher && ze == nz) {
            local_chi += plane_euler_3d<true>(
                nullptr, prev_bits.data(), ny, n_words, interrupt);
          }

          Slab3D &dst = slabs[si];
          if (active_slabs > 1u) {
            if (si + 1u == active_slabs) {
              prev_fg.runs.clear();
              prev_fg.row_off.clear();
              if (want_higher) {
                prev_bg.runs.clear();
                prev_bg.row_off.clear();
              }
            }
            dst.n_fg_roots = compact_labels(
                fg_parent, remap_scratch, first_fg.runs, prev_fg.runs, false);
            dst.first_fg = std::move(first_fg);
            dst.last_fg = std::move(prev_fg);
            if (want_higher) {
              dst.n_bg_roots = compact_labels(
                  bg_parent, remap_scratch, first_bg.runs, prev_bg.runs, true);
              dst.first_bg = std::move(first_bg);
              dst.last_bg = std::move(prev_bg);
            }
          }
          dst.b0 = local_b0;
          dst.b2 = local_b2;
          dst.chi = local_chi;
        }
      },
      interrupt);

  int64_t total_b0 = 0;
  int64_t total_b2 = 0;
  int64_t total_chi = 0;
  size_t fg_roots = 0;
  size_t bg_roots = 1; // global root 0 = shared exterior
  std::vector<uint32_t> fg_off(active_slabs, 0u);
  std::vector<uint32_t> bg_off(active_slabs, 0u);
  for (unsigned si = 0; si < active_slabs; ++si) {
    total_b0 += slabs[si].b0;
    total_b2 += slabs[si].b2;
    total_chi += slabs[si].chi;
    if (fg_roots + slabs[si].n_fg_roots >=
        static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
      throw std::length_error("3D foreground stitch exceeds 32-bit label bound");
    }
    fg_off[si] = static_cast<uint32_t>(fg_roots);
    fg_roots += slabs[si].n_fg_roots;
    if (want_higher) {
      const uint32_t extra_bg = (slabs[si].n_bg_roots > 1u) ? (slabs[si].n_bg_roots - 1u) : 0u;
      if (bg_roots + extra_bg >=
          static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        throw std::length_error("3D background stitch exceeds 32-bit label bound");
      }
      bg_off[si] = static_cast<uint32_t>(bg_roots);
      bg_roots += extra_bg;
    }
  }

  if (active_slabs > 1u) {
    if (fg_roots > 0u) {
      std::vector<uint32_t> g_fg(fg_roots);
      std::iota(g_fg.begin(), g_fg.end(), 0u);
      for (unsigned si = 0; si < active_slabs; ++si) {
        const uint32_t off = fg_off[si];
        for (Run &r : slabs[si].first_fg.runs) r.label += off;
        for (Run &r : slabs[si].last_fg.runs) r.label += off;
      }
      for (unsigned si = 1u; si < active_slabs; ++si) {
        stitch_planes_3d<FgDiag>(
            g_fg.data(), total_b0, slabs[si - 1u].last_fg, slabs[si].first_fg, ny, interrupt);
        std::vector<Run>().swap(slabs[si - 1u].last_fg.runs);
        std::vector<Run>().swap(slabs[si].first_fg.runs);
      }
    }
    if (want_higher && bg_roots > 1u) {
      std::vector<uint32_t> g_bg(bg_roots);
      std::iota(g_bg.begin(), g_bg.end(), 0u);
      auto map_bg = [](std::vector<Run> &runs, uint32_t off) {
        for (Run &r : runs) {
          if (r.label != 0u) r.label = (r.label - 1u) + off;
        }
      };
      for (unsigned si = 0; si < active_slabs; ++si) {
        map_bg(slabs[si].first_bg.runs, bg_off[si]);
        map_bg(slabs[si].last_bg.runs, bg_off[si]);
      }
      for (unsigned si = 1u; si < active_slabs; ++si) {
        stitch_planes_3d<BgDiag>(
            g_bg.data(), total_b2, slabs[si - 1u].last_bg, slabs[si].first_bg, ny, interrupt);
        std::vector<Run>().swap(slabs[si - 1u].last_bg.runs);
        std::vector<Run>().swap(slabs[si].first_bg.runs);
      }
    }
  }

  out[0] = total_b0;
  if (degrees >= 2) out[1] = total_b0 + total_b2 - total_chi;
  if (degrees >= 3) out[2] = total_b2;
}

void compute_single_mask(const uint8_t *base, const size_t *shape, const int64_t *stride,
                         uint8_t spatial_dim, bool tcon, int degrees,
                         int num_threads, cubicalripser::Interrupt *interrupt,
                         int64_t *out) {
  std::fill_n(out, degrees, int64_t{0});

  struct Axis {
    size_t n;
    int64_t s;
  };
  std::array<Axis, 4> axes{};
  int eff_d = 0;
  for (uint8_t a = 0; a < spatial_dim; ++a) {
    const size_t n = shape[a];
    if (n <= 1u) continue;
    int64_t s = stride[a];
    if (s < 0) {
      base += static_cast<std::ptrdiff_t>(n - 1u) * static_cast<std::ptrdiff_t>(s);
      s = -s;
    }
    axes[eff_d++] = {n, s};
  }

  if (eff_d == 0) {
    out[0] = (*base != 0) ? 1 : 0;
    return;
  }
  if (eff_d > 3) {
    throw std::invalid_argument("fast binary Betti kernel supports at most 3 non-singleton axes");
  }

  // Pick the inner row axis `x`: a zero-stride broadcast axis packs in O(nx/64)
  // via std::fill_n; otherwise prefer smallest positive stride (contiguous
  // memory reads), breaking ties by larger length.
  int best_x = 0;
  auto better_x = [](const Axis &a, const Axis &b) {
    const bool az = (a.s == 0), bz = (b.s == 0);
    if (az != bz) return az;
    if (az && bz) return a.n > b.n;
    if (a.s != b.s) return a.s < b.s;
    return a.n > b.n;
  };
  for (int i = 1; i < eff_d; ++i) {
    if (better_x(axes[i], axes[best_x])) best_x = i;
  }
  std::swap(axes[best_x], axes[eff_d - 1]);

  if (eff_d == 1) {
    out[0] = compute_betti_1d(base, axes[0].n, axes[0].s, num_threads, interrupt);
    return;
  }

  if (eff_d == 2) {
    if (tcon) {
      compute_betti_2d<1u>(base, axes[0].n, axes[0].s, axes[1].n, axes[1].s,
                           degrees, num_threads, interrupt, out);
    } else {
      compute_betti_2d<0u>(base, axes[0].n, axes[0].s, axes[1].n, axes[1].s,
                           degrees, num_threads, interrupt, out);
    }
    return;
  }

  // eff_d == 3: pick the longer of axes[0], axes[1] as the outer slab axis `z`
  // so `(2, N, N)` still parallelizes across `N` slabs and keeps `ny` small.
  if (axes[0].n < axes[1].n) {
    std::swap(axes[0], axes[1]);
  }
  if (tcon) {
    compute_betti_3d<true>(base, axes[0].n, axes[0].s, axes[1].n, axes[1].s,
                           axes[2].n, axes[2].s, degrees, num_threads, interrupt, out);
  } else {
    compute_betti_3d<false>(base, axes[0].n, axes[0].s, axes[1].n, axes[1].s,
                            axes[2].n, axes[2].s, degrees, num_threads, interrupt, out);
  }
}

} // namespace

bool supports_fast_betti(const size_t *shape, uint8_t spatial_dim) noexcept {
  if (spatial_dim < 1u || spatial_dim > 4u) return false;
  int eff_d = 0;
  for (uint8_t a = 0; a < spatial_dim; ++a) {
    if (shape[a] == 0u) return false;
    if (shape[a] > 1u) ++eff_d;
  }
  return eff_d <= 3;
}

void compute_betti_numbers(const BinaryMaskBatch &batch, int64_t *out) {
  if (batch.spatial_dim < 1u || batch.spatial_dim > 4u) {
    throw std::invalid_argument("Expected 1 to 4 spatial axes");
  }
  if (batch.leading_dim > 2u) {
    throw std::invalid_argument("Expected at most 2 leading batch/channel axes");
  }
  size_t map_voxels = 1u;
  for (uint8_t a = 0; a < batch.spatial_dim; ++a) {
    if (batch.shape[a] == 0u) {
      throw std::invalid_argument("spatial axes must be nonempty");
    }
    if (batch.shape[a] > std::numeric_limits<size_t>::max() / map_voxels) {
      throw std::length_error("binary mask voxel count overflows size_t");
    }
    map_voxels *= batch.shape[a];
  }
  if (!supports_fast_betti(batch.shape, batch.spatial_dim)) {
    throw std::invalid_argument("4D binary mask without singleton axes requires compute_ph");
  }

  const int degrees = betti_degree_count(batch.spatial_dim, batch.maxdim);
  const size_t n0 = (batch.leading_dim >= 1u) ? batch.leading_shape[0] : 1u;
  const size_t n1 = (batch.leading_dim >= 2u) ? batch.leading_shape[1] : 1u;
  if (n0 == 0u || n1 == 0u) return;
  if (n0 > std::numeric_limits<size_t>::max() / n1) {
    throw std::length_error("batch size overflows size_t");
  }
  const size_t batch_count = n0 * n1;

  auto ptr_for = [&](size_t idx) -> const uint8_t * {
    const uint8_t *p = batch.data;
    if (batch.leading_dim == 1u) {
      p += static_cast<std::ptrdiff_t>(idx) *
           static_cast<std::ptrdiff_t>(batch.leading_stride[0]);
    } else if (batch.leading_dim == 2u) {
      const size_t i0 = idx / n1;
      const size_t i1 = idx - i0 * n1;
      p += static_cast<std::ptrdiff_t>(i0) *
               static_cast<std::ptrdiff_t>(batch.leading_stride[0]) +
           static_cast<std::ptrdiff_t>(i1) *
               static_cast<std::ptrdiff_t>(batch.leading_stride[1]);
    }
    return p;
  };

  if (batch_count == 1u) {
    compute_single_mask(ptr_for(0u), batch.shape, batch.stride, batch.spatial_dim,
                        batch.tconstruction, degrees, batch.num_threads,
                        batch.interrupt, out);
    return;
  }

  const size_t total_work =
      (batch_count > std::numeric_limits<size_t>::max() / map_voxels)
          ? std::numeric_limits<size_t>::max()
          : (batch_count * map_voxels);
  const unsigned total_workers = worker_count(batch.num_threads, total_work, size_t{1} << 14);

  // For small batches (< 8) of large (>= 1M-voxel) volumes, run sequentially
  // over the batch so each volume uses inner slab parallelism without nested
  // thread creation; otherwise parallelize directly across the batch.
  if (batch_count < std::min<size_t>(total_workers, 8u) &&
      map_voxels >= (size_t{1} << 20)) {
    for (size_t idx = 0; idx < batch_count; ++idx) {
      check_interrupt(batch.interrupt);
      compute_single_mask(ptr_for(idx), batch.shape, batch.stride, batch.spatial_dim,
                          batch.tconstruction, degrees, batch.num_threads,
                          batch.interrupt, out + idx * static_cast<size_t>(degrees));
    }
    return;
  }

  const unsigned outer_workers =
      static_cast<unsigned>(std::min<size_t>(total_workers, batch_count));
  parallel_blocks(
      batch_count, outer_workers,
      [&](unsigned, size_t b, size_t e) {
        for (size_t idx = b; idx < e; ++idx) {
          check_interrupt(batch.interrupt);
          compute_single_mask(ptr_for(idx), batch.shape, batch.stride, batch.spatial_dim,
                              batch.tconstruction, degrees, 1,
                              batch.interrupt, out + idx * static_cast<size_t>(degrees));
        }
      },
      batch.interrupt);
}
