/* SPDX-License-Identifier: LGPL-3.0-or-later
 * This file is part of CubicalRipser.
 * See LICENSE and COPYING in the project root for full license terms.
 */
/* ph_2d.cpp -- specialized 2-D persistent homology computation
 *   H_0 is computed by union-find on the vertices, sweeping edges by
 *            ascending birth.
 *   H_1 is computed by Alexander duality on S^2 -- union-find on the 2-cells plus
 *            one virtual "outside" component, sweeping edges by descending
 *            birth. This avoids the priority-queue-based column reduction
 *            entirely.
 *
 * Implementation notes:
 *   - Most edges are in apparent pairs, which one parallel scan of the grid
 *     finds before anything is sorted (see find_apparent_pairs below).  Their
 *     unions are made upfront, and only the other edges, the critical ones,
 *     are sorted and swept.
 *   - We sort a compact 16-byte (t, edge coordinate) array of the critical
 *     edges once and iterate forward for H_0 and backward for H_1, so the sort
 *     cost is paid only once.
 *   - Neither the edges nor their cells are stored: the vertices, squares and
 *     creator pixel of an edge are recomputed from its coordinate when it is
 *     swept or emitted, and the births of edges, vertices and squares from
 *     the pixels.  Besides the image, the memory is a union-find parent per
 *     vertex and per square, one byte per cell during the scan, and the
 *     sort records of the critical edges.
 *   - With many critical edges and components (tiled_sweeps_pay), the H_0 and
 *     H_1 sweeps run in parallel on multiple workers by compressing the
 *     apparent-pair forest and partitioning critical roots into spatial tiles
 *     (up to 64 tiles).  Each tile filters guaranteed local cycles with a
 *     scratch union-find and performs untainted elder-rule merges (and
 *     one-sided untainted absorptions of a strictly younger root into a
 *     tainted tile root) using per-root first-cut timestamps.  Cut edges,
 *     torus edges with nonzero winding parity, edges incident to the outside,
 *     and deferred edges are stitched sequentially in step order.  To keep
 *     peak memory bounded, the H_0 and H_1 parallel phases reuse one scratch
 *     parent array and one first-cut array, release H_0's arrays before H_1,
 *     and reserve `writepairs` once to its exact final size before emitting
 *     pairs in parallel.
 */

#include "ph_2d.h"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "config.h"
#include "cube.h"
#include "dense_cubical_grids.h"
#include "interrupt.h"
#include "parallel.h"
#include "union_find.h"
#include "write_pairs.h"

namespace {

constexpr uint32_t INVALID_ID = std::numeric_limits<uint32_t>::max();
// Edges a sweep passes between two looks at Config::interrupt.
constexpr size_t kInterruptEdges = size_t{1} << 20;

struct FastDivU32 {
    uint32_t d;
    uint64_t inv;
    explicit FastDivU32(uint32_t divisor = 1u)
        : d(divisor), inv((uint64_t{1} << 32) / divisor) {}
    inline void divmod(uint32_t n, uint32_t& q, uint32_t& r) const {
        q = static_cast<uint32_t>((static_cast<uint64_t>(n) * inv) >> 32);
        r = n - q * d;
        if (r >= d) { ++q; r -= d; }
    }
    inline uint32_t div(uint32_t n) const {
        uint32_t q, r;
        divmod(n, q, r);
        return q;
    }
};

struct TileLayout {
    uint32_t gw, gh, tx, ty, tw, th, nt;
    FastDivU32 div_gw, div_tw, div_th;

    TileLayout(uint32_t gw_, uint32_t gh_)
        : gw(gw_ ? gw_ : 1u), gh(gh_ ? gh_ : 1u),
          tx(1u), ty(1u), tw(1u), th(1u), nt(1u),
          div_gw(gw_ ? gw_ : 1u), div_tw(1u), div_th(1u) {
        while (static_cast<uint64_t>(tx) * ty < 64u) {
            const uint32_t sx = (gw + tx - 1u) / tx;
            const uint32_t sy = (gh + ty - 1u) / ty;
            if (sx >= sy && sx >= 32u) tx *= 2u;
            else if (sy >= 32u) ty *= 2u;
            else if (sx >= 32u) tx *= 2u;
            else break;
        }
        tw = (gw + tx - 1u) / tx;
        th = (gh + ty - 1u) / ty;
        nt = tx * ty;
        div_tw = FastDivU32(tw);
        div_th = FastDivU32(th);
    }

    inline uint32_t tile_of(uint32_t r) const {
        uint32_t ry, rx;
        div_gw.divmod(r, ry, rx);
        return div_tw.div(rx) + tx * div_th.div(ry);
    }
};

inline void atomic_min_u32(std::atomic<uint32_t>& a, uint32_t val) {
    uint32_t cur = a.load(std::memory_order_relaxed);
    while (val < cur &&
           !a.compare_exchange_weak(cur, val, std::memory_order_relaxed)) {}
}

// Compresses the static apparent-pair forest using caller-owned `scratch`
// (sized to parent.size()), leaving `scratch` allocated for immediate reuse
// as the tile-local union-find.  On the 2-torus, XOR winding parities to the
// root are accumulated in `parity`.
void compress_forest_reuse(std::vector<uint32_t>& parent,
                           std::vector<uint32_t>& scratch,
                           std::vector<uint8_t>* parity,
                           size_t n,
                           unsigned workers,
                           cubicalripser::Interrupt* interrupt) {
    if (n == 0) return;
    if (scratch.size() != parent.size()) scratch.resize(parent.size());
    std::vector<uint8_t> out_pty(parity ? n : 0);
    std::atomic<bool> need_jump{false};

    const uint32_t* p0 = parent.data();
    uint32_t* p1 = scratch.data();
    const uint8_t* w0 = parity ? parity->data() : nullptr;
    uint8_t* w1 = parity ? out_pty.data() : nullptr;

    cubicalripser::parallel_blocks(
        n, workers,
        [&](unsigned, size_t b, size_t e) {
            bool local_need = false;
            if (!w0) {
                for (size_t i = b; i < e; ++i) {
                    if ((i - b) % kInterruptEdges == 0) cubicalripser::check_interrupt(interrupt);
                    uint32_t r = p0[i];
                    unsigned steps = 0;
                    while (p0[r] != r && steps < 32u) { r = p0[r]; ++steps; }
                    p1[i] = r;
                    if (p0[r] != r) local_need = true;
                }
            } else {
                for (size_t i = b; i < e; ++i) {
                    if ((i - b) % kInterruptEdges == 0) cubicalripser::check_interrupt(interrupt);
                    uint32_t r = static_cast<uint32_t>(i);
                    uint8_t acc = 0;
                    unsigned steps = 0;
                    while (p0[r] != r && steps < 32u) {
                        acc ^= w0[r];
                        r = p0[r];
                        ++steps;
                    }
                    p1[i] = r;
                    w1[i] = acc;
                    if (p0[r] != r) local_need = true;
                }
            }
            if (local_need) need_jump.store(true, std::memory_order_relaxed);
        },
        interrupt);

    parent.swap(scratch);
    if (parity) parity->swap(out_pty);

    while (need_jump.load(std::memory_order_relaxed)) {
        need_jump.store(false, std::memory_order_relaxed);
        const uint32_t* sp = parent.data();
        uint32_t* dp = scratch.data();
        const uint8_t* sw = parity ? parity->data() : nullptr;
        uint8_t* dw = parity ? out_pty.data() : nullptr;
        cubicalripser::parallel_blocks(
            n, workers,
            [&](unsigned, size_t b, size_t e) {
                bool local_need = false;
                if (!sw) {
                    for (size_t i = b; i < e; ++i) {
                        if ((i - b) % kInterruptEdges == 0) cubicalripser::check_interrupt(interrupt);
                        uint32_t r = sp[i];
                        r = sp[r]; r = sp[r]; r = sp[r];
                        dp[i] = r;
                        if (sp[r] != r) local_need = true;
                    }
                } else {
                    for (size_t i = b; i < e; ++i) {
                        if ((i - b) % kInterruptEdges == 0) cubicalripser::check_interrupt(interrupt);
                        uint32_t r = sp[i];
                        uint8_t acc = sw[i];
                        acc ^= sw[r]; r = sp[r];
                        acc ^= sw[r]; r = sp[r];
                        acc ^= sw[r]; r = sp[r];
                        dp[i] = r;
                        dw[i] = acc;
                        if (sp[r] != r) local_need = true;
                    }
                }
                if (local_need) need_jump.store(true, std::memory_order_relaxed);
            },
            interrupt);
        parent.swap(scratch);
        if (parity) parity->swap(out_pty);
    }
}

struct TileEdge {
    uint32_t step;
    uint32_t ru;
    uint32_t rv;
};

struct PairRec {
    uint32_t step;
    uint32_t younger;
};

template <typename Item, typename KeyFn>
void radix_sort_u32(std::vector<Item>& items, unsigned workers, KeyFn key_of,
                    cubicalripser::Interrupt* interrupt) {
    const size_t n = items.size();
    if (n <= 1) return;
    if (workers <= 1 || n < 16384) {
        std::sort(items.begin(), items.end(),
                  [&](const Item& a, const Item& b) { return key_of(a) < key_of(b); });
        return;
    }
    std::vector<Item> tmp(n);
    std::vector<uint32_t> hist;
    Item* a = items.data();
    Item* b = tmp.data();
    for (unsigned pass = 0; pass < 3u; ++pass) {
        const unsigned shift = pass * 11u;
        const Item* src = a;
        Item* dst = b;
        if (cubicalripser::radix_pass(
                n, 2048u, workers, hist,
                [src, shift, key_of](size_t i) {
                    return static_cast<unsigned>((key_of(src[i]) >> shift) & 2047u);
                },
                [src, dst](size_t i, uint32_t pos) { dst[pos] = src[i]; }, interrupt)) {
            std::swap(a, b);
        }
    }
    if (a != items.data()) items.swap(tmp);
}


// 16-byte sort record of a critical edge: its birth and its packed coordinate
// (type, ex, ey).  The records are made in the order of the edge scan (all
// x-edges, then all y-edges, each by ey then ex), so a stable sort by t gives
// the edge order: by birth, then by that scan order.
struct SortKey {
    double t;
    uint64_t coord;
};

// Convert a double to a uint64_t whose unsigned ordering matches the
// double's natural ordering (handles negative numbers and -0.0 correctly).
inline uint64_t double_to_radix(double d) {
    uint64_t u;
    std::memcpy(&u, &d, sizeof(u));
    return (u & (1ULL << 63)) ? ~u : (u | (1ULL << 63));
}

inline bool try_uint_bucket(double d, uint32_t max_value, uint32_t& out) {
    if (!(d >= 0.0) || d > static_cast<double>(max_value)) return false;
    const uint32_t v = static_cast<uint32_t>(d);
    if (static_cast<double>(v) != d) return false;
    out = v;
    return true;
}

inline bool try_int32(double d, int32_t& out) {
    if (!(d >= INT32_MIN && d <= INT32_MAX)) return false;
    out = static_cast<int32_t>(d);
    return static_cast<double>(out) == d;
}

bool detect_counting_sort_limit(const std::vector<SortKey>& keys, uint32_t& max_value) {
    uint32_t observed_max = 0u;
    for (const auto& key : keys) {
        uint32_t bucket = 0;
        if (!try_uint_bucket(key.t, 0xffffu, bucket)) return false;
        observed_max = std::max(observed_max, bucket);
    }
    max_value = (observed_max <= 0xffu) ? 0xffu : 0xffffu;
    return true;
}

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

// Stable counting sort of `N` keys from `src` into `dst` ascending by `.t`,
// integers from `least` to `greatest`, at most 65535 apart (-0.0 and +0.0 equal).
// Returns whichever of `src` or `dst` holds the sorted output.
SortKey* counting_sort_raw(SortKey* src, SortKey* dst, size_t N, int32_t least,
                           int32_t greatest, unsigned workers,
                           cubicalripser::Interrupt* interrupt) {
    if (N <= 1) return src;

    const auto bucket_of = [least](const SortKey& key) {
        return static_cast<uint32_t>(static_cast<int32_t>(key.t) - least);
    };
    const unsigned bucket_count = static_cast<unsigned>(greatest - least) + 1u;

    if (workers <= 1) {
        std::vector<uint32_t> counts(bucket_count, 0u);
        for (size_t i = 0; i < N;) {
            cubicalripser::check_interrupt(interrupt);
            for (const size_t stop = i + std::min(kInterruptEdges, N - i); i < stop; ++i) {
                counts[bucket_of(src[i])]++;
            }
        }
        uint32_t sum = 0;
        for (unsigned i = 0; i < bucket_count; ++i) {
            const uint32_t c = counts[i];
            counts[i] = sum;
            sum += c;
        }
        for (size_t i = 0; i < N;) {
            cubicalripser::check_interrupt(interrupt);
            for (const size_t stop = i + std::min(kInterruptEdges, N - i); i < stop; ++i) {
                dst[counts[bucket_of(src[i])]++] = src[i];
            }
        }
        return dst;
    }

    std::vector<uint32_t> histogram;
    if (cubicalripser::radix_pass(
            N, bucket_count, workers, histogram,
            [src, bucket_of](size_t i) { return bucket_of(src[i]); },
            [src, dst](size_t i, uint32_t pos) { dst[pos] = src[i]; },
            interrupt)) {
        return dst;
    }
    return src;
}

void copy_keys_parallel(const SortKey* src, SortKey* dst, size_t N,
                        unsigned workers, cubicalripser::Interrupt* interrupt) {
    cubicalripser::parallel_blocks(
        N, workers,
        [src, dst, interrupt](unsigned, size_t b, size_t e) {
            for (size_t i = b; i < e;) {
                cubicalripser::check_interrupt(interrupt);
                const size_t chunk = std::min(kInterruptEdges, e - i);
                std::memcpy(dst + i, src + i, chunk * sizeof(SortKey));
                i += chunk;
            }
        },
        interrupt);
}

void counting_sort_by_t(std::vector<SortKey>& keys, int32_t least,
                        int32_t greatest, unsigned workers,
                        cubicalripser::Interrupt* interrupt) {
    const size_t N = keys.size();
    if (N <= 1) return;
    std::unique_ptr<SortKey[]> tmp(new SortKey[N]);
    SortKey* out = counting_sort_raw(keys.data(), tmp.get(), N, least, greatest,
                                     workers, interrupt);
    if (out != keys.data()) {
        copy_keys_parallel(out, keys.data(), N, workers, interrupt);
    }
}

// LSD radix sort of `N` keys ascending by `.t`. Stable for ties (preserves
// input order).  Returns whichever of `a` or `b` holds the sorted output.
//
// Six passes of 11-bit digits cover 66 bits (more than the 64 needed) and
// keep each per-pass histogram small enough (8 KiB) to live in L1.  The radix
// key is recomputed from `.t` where it is needed (three integer operations)
// rather than carried in arrays of its own: those cost 16 more bytes per
// edge, and their extra 2048 write streams made each scatter pass slower
// (measured on x86-64 with 4 KiB pages).
SortKey* radix_sort_raw(SortKey* a, SortKey* b, size_t N, unsigned workers,
                        cubicalripser::Interrupt* interrupt,
                        uint64_t diff_bits = ~uint64_t{0}) {
    if (N <= 1 || diff_bits == 0ULL) return a;

    constexpr int RADIX_BITS = 11;
    constexpr int N_PASSES = 6;
    constexpr unsigned BUCKETS = 1u << RADIX_BITS;
    constexpr uint64_t MASK = BUCKETS - 1;

    if (workers <= 1) {
        // Not routed through the generic radix_pass helper, which measured
        // 1.10x slower on 2048^2/4096^2 single-threaded.  All six histograms
        // are counted in one read, and a pass whose digit is the same for
        // every key would move nothing, so it is skipped.
        std::vector<uint32_t> hist(static_cast<size_t>(N_PASSES) * BUCKETS, 0u);
        uint32_t* const h = hist.data();
        for (size_t i = 0; i < N;) {
            cubicalripser::check_interrupt(interrupt);
            for (const size_t stop = i + std::min(kInterruptEdges, N - i); i < stop; ++i) {
                const uint64_t k = double_to_radix(a[i].t);
                for (int pass = 0; pass < N_PASSES; ++pass) {
                    ++h[pass * BUCKETS + ((k >> (pass * RADIX_BITS)) & MASK)];
                }
            }
        }
        for (int pass = 0; pass < N_PASSES; ++pass) {
            const int shift = pass * RADIX_BITS;
            if (((diff_bits >> shift) & MASK) == 0ULL) continue;
            uint32_t* const ph = h + pass * BUCKETS;
            if (ph[(double_to_radix(a[0].t) >> shift) & MASK] == N) continue;
            uint32_t sum = 0;
            for (unsigned i = 0; i < BUCKETS; ++i) {
                const uint32_t c = ph[i];
                ph[i] = sum;
                sum += c;
            }
            for (size_t i = 0; i < N;) {
                cubicalripser::check_interrupt(interrupt);
                for (const size_t stop = i + std::min(kInterruptEdges, N - i); i < stop; ++i) {
                    const uint32_t pos = ph[(double_to_radix(a[i].t) >> shift) & MASK]++;
                    b[pos] = a[i];
                }
            }
            std::swap(a, b);
        }
    } else {
        std::vector<uint32_t> histogram;
        for (int pass = 0; pass < N_PASSES; ++pass) {
            const int shift = pass * RADIX_BITS;
            if (((diff_bits >> shift) & MASK) == 0ULL) continue;
            // Capture the buffer pointers by value; a by-reference capture makes
            // the compiler reload them from the stack on every element.
            const SortKey* src = a;
            SortKey* dst = b;
            if (cubicalripser::radix_pass(
                    N, BUCKETS, workers, histogram,
                    [src, shift, MASK](size_t i) {
                        return static_cast<unsigned>((double_to_radix(src[i].t) >> shift) & MASK);
                    },
                    [src, dst](size_t i, uint32_t pos) { dst[pos] = src[i]; },
                    interrupt)) {
                std::swap(a, b);
            }
        }
    }
    return a;
}

void radix_sort_by_t(std::vector<SortKey>& keys, unsigned workers,
                     cubicalripser::Interrupt* interrupt) {
    const size_t N = keys.size();
    if (N <= 1) return;
    std::unique_ptr<SortKey[]> tmp(new SortKey[N]);
    SortKey* out = radix_sort_raw(keys.data(), tmp.get(), N, workers, interrupt);
    if (out != keys.data()) {
        copy_keys_parallel(out, keys.data(), N, workers, interrupt);
    }
}

void sort_keys_by_t(std::vector<SortKey>& keys, unsigned workers,
                    cubicalripser::Interrupt* interrupt) {
    if (keys.size() <= 1) return;

    uint32_t counting_limit = 0u;
    if (detect_counting_sort_limit(keys, counting_limit)) {
        counting_sort_by_t(keys, 0, static_cast<int32_t>(counting_limit), workers, interrupt);
        return;
    }
    radix_sort_by_t(keys, workers, interrupt);
}

inline uint64_t pack_edge_coord(uint32_t etype, uint32_t ex, uint32_t ey) {
    return (static_cast<uint64_t>(etype) << 62) |
           (static_cast<uint64_t>(ex) << 31) |
           static_cast<uint64_t>(ey);
}

inline void unpack_edge_coord(uint64_t packed, uint32_t& etype, uint32_t& ex, uint32_t& ey) {
    etype = static_cast<uint32_t>(packed >> 62);
    ex = static_cast<uint32_t>((packed >> 31) & 0x7fffffffu);
    ey = static_cast<uint32_t>(packed & 0x7fffffffu);
}

// The edge an apparent pair takes at its vertex (for H_0) or at its square
// (for H_1), or NONE for a critical cell.  At vertex (x, y): XFROM is the
// x-edge (x, y), XTO the x-edge (x-1, y), YFROM the y-edge (x, y) and YTO the
// y-edge (x, y-1).  At square (x, y): XNEAR is the x-edge (x, y), XFAR the
// x-edge (x, y+1), YNEAR the y-edge (x, y) and YFAR the y-edge (x+1, y).
// Coordinates past an end of a periodic axis wrap.
enum : uint8_t { V_NONE = 0, V_XFROM, V_XTO, V_YFROM, V_YTO };
enum : uint8_t { S_NONE = 0, S_XNEAR, S_XFAR, S_YNEAR, S_YFAR };

// The cells of one computation and the births of its edges.  Small and copied
// into each worker of the scans, which keeps its fields in registers there.
//
// Pixel (x, y) is pix[x + IH * y].  An x-edge (ex, ey) joins vertices (ex, ey)
// and (ex+1, ey), a y-edge (ex, ey) joins (ex, ey) and (ex, ey+1), and square
// (sx, sy) has vertex (sx, sy) as its first corner.  On a periodic axis, where
// pixels, vertices and squares are equally many, coordinates wrap past the
// ends; on the others they are never asked past them.
//
// Square (sx, sy) is numbered sx + IH * sy, the index of pixel (sx, sy): its
// own pixel under T, its first corner under V.  The numbers keep the order of
// (sy, sx); under V without a periodic x-axis, where a row has one square
// fewer than pixels, the number at the end of each row is unused.
template <bool Periodic>
struct PlanarGrid {
    const double* pix;
    uint32_t IH, IW;  // pixels
    uint32_t VH, VW;  // vertices
    uint32_t SH, SW;  // squares
    uint32_t EX_RANGE_X, EX_RANGE_Y;  // x-edges
    uint32_t EY_RANGE_X, EY_RANGE_Y;  // y-edges
    bool one_dim, tcon, px, py;
    double threshold;

    double pix_at(uint32_t x, uint32_t y) const {
        return pix[static_cast<size_t>(x) + static_cast<size_t>(IH) * y];
    }
    uint32_t next_x(uint32_t c) const {
        if constexpr (Periodic) { if (px && c + 1u == IH) return 0u; }
        return c + 1u;
    }
    uint32_t next_y(uint32_t c) const {
        if constexpr (Periodic) { if (py && c + 1u == IW) return 0u; }
        return c + 1u;
    }
    uint32_t prev_x(uint32_t c) const {
        if constexpr (Periodic) { if (px && c == 0u) return IH - 1u; }
        return c - 1u;
    }
    uint32_t prev_y(uint32_t c) const {
        if constexpr (Periodic) { if (py && c == 0u) return IW - 1u; }
        return c - 1u;
    }
    uint32_t vx_lin(uint32_t x, uint32_t y) const {
        return static_cast<uint32_t>(static_cast<size_t>(x) + static_cast<size_t>(VH) * y);
    }
    uint32_t sq_lin(uint32_t sx, uint32_t sy) const {
        return static_cast<uint32_t>(static_cast<size_t>(sx) + static_cast<size_t>(IH) * sy);
    }
    // An edge's place in the edge scan, the order that breaks ties of birth.
    uint64_t x_index(uint32_t ex, uint32_t ey) const {
        return static_cast<uint64_t>(ex) + static_cast<uint64_t>(EX_RANGE_X) * ey;
    }
    uint64_t y_index(uint32_t ex, uint32_t ey) const {
        return static_cast<uint64_t>(EX_RANGE_X) * EX_RANGE_Y +
               static_cast<uint64_t>(ex) + static_cast<uint64_t>(EY_RANGE_X) * ey;
    }
    // Squares on either side of an x-edge (above: ey-1, below: ey) and of a
    // y-edge (left: ex-1, right: ex).  In a V-construction image one pixel
    // high or wide, an edge has no square on either side.
    bool has_above(uint32_t ey) const { return py || ey >= 1u; }
    bool has_below(uint32_t ey) const { return ey < SW; }
    bool has_left(uint32_t ex) const { return px || ex >= 1u; }
    bool has_right(uint32_t ex) const { return ex < SH; }

    // Births of the edges: the larger of the two vertices (V) or the smaller
    // of the two squares, the threshold standing for a missing one (T).
    // The argument order of std::max/std::min decides which of two equal
    // values of different sign (+0.0, -0.0) is the birth, so it is fixed.
    double x_edge_birth(uint32_t ex, uint32_t ey) const {
        if (one_dim) {
            return tcon ? pix_at(ex, 0) : std::max(pix_at(ex, 0), pix_at(ex + 1, 0));
        }
        if (tcon) {
            const double pa = has_above(ey) ? pix_at(ex, prev_y(ey)) : threshold;
            const double pb = has_below(ey) ? pix_at(ex, ey) : threshold;
            return std::min(pa, pb);
        }
        return std::max(pix_at(ex, ey), pix_at(next_x(ex), ey));
    }
    double y_edge_birth(uint32_t ex, uint32_t ey) const {
        if (tcon) {
            const double pl = has_left(ex) ? pix_at(prev_x(ex), ey) : threshold;
            const double pr = has_right(ex) ? pix_at(ex, ey) : threshold;
            return std::min(pl, pr);
        }
        return std::max(pix_at(ex, ey), pix_at(ex, next_y(ey)));
    }
    // Birth of vertex (vx, vy) under T: the smallest of the pixels around it,
    // and the threshold, taken in this order.
    double t_vertex_birth(uint32_t vx, uint32_t vy) const {
        double m = threshold;
        if (one_dim) {
            if (vx > 0) m = std::min(m, pix_at(vx - 1, 0));
            if (vx < IH) m = std::min(m, pix_at(vx, 0));
            return m;
        }
        const bool left = px || vx > 0;
        const bool up = py || vy > 0;
        if (left && up) m = std::min(m, pix_at(prev_x(vx), prev_y(vy)));
        if (vx < IH && up) m = std::min(m, pix_at(vx, prev_y(vy)));
        if (left && vy < IW) m = std::min(m, pix_at(prev_x(vx), vy));
        if (vx < IH && vy < IW) m = std::min(m, pix_at(vx, vy));
        return m;
    }
    // Birth of vertex v: under V its pixel's value (v is the pixel's index).
    double vertex_birth(uint32_t v) const {
        if (!tcon) return pix[v];
        const uint32_t vy = v / VH;
        return t_vertex_birth(v - vy * VH, vy);
    }
    // Birth of square s: its pixel (T), or the first largest of its corners
    // in the order (x, y), (x+1, y), (x+1, y+1), (x, y+1) (V).
    double square_birth(uint32_t s) const {
        if (tcon) return pix[s];
        std::ptrdiff_t dx = 1;
        std::ptrdiff_t dy = static_cast<std::ptrdiff_t>(IH);
        if constexpr (Periodic) {
            const uint32_t sy = s / IH;
            const uint32_t sx = s - sy * IH;
            if (px && sx + 1u == IH) dx = 1 - static_cast<std::ptrdiff_t>(IH);
            if (py && sy + 1u == IW) dy = -static_cast<std::ptrdiff_t>(IH) * (IW - 1u);
        }
        const double* const p = pix + s;
        const double p00 = p[0], p10 = p[dx], p11 = p[dx + dy], p01 = p[dy];
        double mv = p00;
        if (p10 > mv) mv = p10;
        if (p11 > mv) mv = p11;
        if (p01 > mv) mv = p01;
        return mv;
    }
};

// What the apparent-pair scan learns on its way about the edge births the
// sort below sees (those below the threshold, and in 2D without a threshold
// below DBL_MAX also those at it) and about the pixels.
struct ScanFlags {
    bool integral = true;    // every birth is an integer in a range <= 65535,
    int32_t least = INT32_MAX, greatest = INT32_MIN;  // from least to greatest
    bool neg_zero = false;   // some birth is -0.0
    bool pos_zero = false;   // some birth is +0.0
    // Some pixel is NaN or above the threshold (gridFromArray clamps every
    // other value, the embedded frame included); the order is then not one
    // the apparent pairs can rely on.
    bool irregular = false;

    void merge(const ScanFlags& o) {
        integral = integral && o.integral;
        least = std::min(least, o.least);
        greatest = std::max(greatest, o.greatest);
        if (integral && least <= greatest &&
            static_cast<int64_t>(greatest) - least > 0xffff) {
            integral = false;
        }
        neg_zero = neg_zero || o.neg_zero;
        pos_zero = pos_zero || o.pos_zero;
        irregular = irregular || o.irregular;
    }
    // Every birth is an integer in [0, 65535].
    bool small_int() const { return integral && least >= 0 && greatest <= 0xffff; }
};

// Dedicated O(N) stack-contraction H_0 solver for non-periodic 1D time series.
// Returns false only if an unclamped/NaN pixel (`flags.irregular`) is found so
// the caller can fall back to the irregular all-critical sweep.
template <bool TCon>
bool compute_PH_1d(DenseCubicalGrids::PlanarBuffer& pix_storage,
                   const double* pix_data, uint32_t IH, double threshold,
                   unsigned workers, bool keep_pix,
                   std::vector<WritePairs>& writepairs,
                   cubicalripser::Interrupt* interrupt) {
    const uint32_t VH = TCon ? (IH + 1u) : IH;
    const uint32_t EX_RANGE_X = TCon ? IH : (IH > 0u ? IH - 1u : 0u);
    if (VH == 0u) {
        if (!keep_pix) pix_storage.clear();
        return true;
    }

    auto vertex_birth = [pix_data, IH, threshold](uint32_t v) -> double {
        if constexpr (!TCon) {
            return pix_data[v];
        } else {
            double m = threshold;
            if (v > 0u) m = std::min(m, pix_data[v - 1u]);
            if (v < IH) m = std::min(m, pix_data[v]);
            return m;
        }
    };
    auto edge_birth = [pix_data](uint32_t e) -> double {
        if constexpr (TCon) {
            return pix_data[e];
        } else {
            return std::max(pix_data[e], pix_data[e + 1u]);
        }
    };
    auto vertex_pixel = [pix_data, IH](uint32_t vx, double b) -> uint32_t {
        if constexpr (!TCon) {
            return vx;
        } else {
            if (vx < IH && pix_data[vx] == b) return vx;
            if (vx > 0u && pix_data[vx - 1u] == b) return vx - 1u;
            return (vx == 0u) ? 0u : vx - 1u;
        }
    };
    auto edge_pixel = [pix_data](uint32_t ex) -> uint32_t {
        if constexpr (TCon) {
            return ex;
        } else {
            return (pix_data[ex] >= pix_data[ex + 1u]) ? ex : (ex + 1u);
        }
    };

    struct StackItem1D {
        double b;
        uint64_t ek;
        uint32_t v;
        uint32_t e;
    };
    struct PairRec1D {
        uint32_t edge;
        uint32_t younger;
    };
    struct ChunkState1D {
        std::vector<StackItem1D> S;
        size_t base{0};
        bool wall{false};
    };

    // Align chunk starts to multiples of 1024 vertices (16 uint64_t words =
    // 128 bytes) so each worker's death-edge bitmap writes are cache-line
    // disjoint without atomics during the parallel chunk scan.
    const size_t raw_chunk = (workers <= 1u)
        ? static_cast<size_t>(VH)
        : (static_cast<size_t>(VH) + workers - 1u) / workers;
    const size_t chunk = (workers <= 1u)
        ? static_cast<size_t>(VH)
        : ((raw_chunk + 1023u) & ~size_t{1023});
    const unsigned n_chunks = static_cast<unsigned>(
        (static_cast<size_t>(VH) + chunk - 1u) / chunk);

    std::vector<ChunkState1D> chunk_states(n_chunks);
    std::vector<std::vector<PairRec1D>> chunk_pairs(n_chunks);
    std::vector<std::vector<uint32_t>> chunk_ess(n_chunks);
    std::vector<ScanFlags> chunk_flags(n_chunks);
    std::vector<uint64_t> bitmap((static_cast<size_t>(EX_RANGE_X) + 63u) / 64u, 0ULL);
    bool bitmap_dirty = false;

    auto older_vert = [](double ba, uint32_t va, double bb, uint32_t vb) -> bool {
        return ba < bb || (!(bb < ba) && va < vb);
    };
    auto less_edge = [](uint64_t ka, uint32_t ea, uint64_t kb, uint32_t eb) -> bool {
        return ka < kb || (ka == kb && ea < eb);
    };

    auto run_scan = [&](auto zero_distinct_tag) -> ScanFlags {
        constexpr bool ZeroDistinct = decltype(zero_distinct_tag)::value;
        for (unsigned w = 0; w < n_chunks; ++w) {
            chunk_states[w].S.clear();
            chunk_states[w].base = 0;
            chunk_states[w].wall = false;
            chunk_pairs[w].clear();
            chunk_ess[w].clear();
            chunk_flags[w] = ScanFlags{};
        }
        if (bitmap_dirty) {
            std::fill(bitmap.begin(), bitmap.end(), 0ULL);
        }
        bitmap_dirty = true;

        auto edge_key = [](double t) -> uint64_t {
            uint64_t u;
            std::memcpy(&u, &t, sizeof(u));
            if constexpr (!ZeroDistinct) {
                if (u == (1ULL << 63)) u = 0; // -0.0 as +0.0
            }
            return u ^ ((uint64_t{0} - (u >> 63)) | (1ULL << 63));
        };
        // Recovers the edge birth from `ek` up to -0.0 -> +0.0, which has
        // identical IEEE `!=` comparison against any vertex birth `b`.
        auto dt_from_ek = [](uint64_t ek) -> double {
            const uint64_t u = (ek & (1ULL << 63)) ? (ek ^ (1ULL << 63)) : ~ek;
            double t;
            std::memcpy(&t, &u, sizeof(t));
            return t;
        };

        uint64_t* const bmap = bitmap.data();
        auto push_item = [&](StackItem1D cur, std::vector<StackItem1D>& S,
                             size_t& base, bool& wall,
                             std::vector<PairRec1D>& out_pairs,
                             std::vector<uint32_t>& out_ess) {
            size_t pops = 0;
            while (S.size() > base &&
                   older_vert(cur.b, cur.v, S.back().b, S.back().v) &&
                   (S.size() > base + 1u
                        ? less_edge(S.back().ek, S.back().e,
                                    S[S.size() - 2u].ek, S[S.size() - 2u].e)
                        : wall)) {
                if (((++pops) & (kInterruptEdges - 1u)) == 0u) {
                    cubicalripser::check_interrupt(interrupt);
                }
                const StackItem1D& top = S.back();
                if (top.b != dt_from_ek(top.ek)) {
                    out_pairs.push_back({top.e, top.v});
                    bmap[top.e >> 6] |= (uint64_t{1} << (top.e & 63u));
                }
                S.pop_back();
            }
            while (S.size() > base &&
                   (cur.e == INVALID_ID ||
                    less_edge(S.back().ek, S.back().e, cur.ek, cur.e)) &&
                   older_vert(S.back().b, S.back().v, cur.b, cur.v)) {
                if (((++pops) & (kInterruptEdges - 1u)) == 0u) {
                    cubicalripser::check_interrupt(interrupt);
                }
                const StackItem1D& top = S.back();
                if (cur.b != dt_from_ek(top.ek)) {
                    out_pairs.push_back({top.e, cur.v});
                    bmap[top.e >> 6] |= (uint64_t{1} << (top.e & 63u));
                }
                cur.v = top.v;
                cur.b = top.b;
                S.pop_back();
            }
            if (cur.e == INVALID_ID && wall) {
                if (cur.b < threshold) out_ess.push_back(cur.v);
                return;
            }
            S.push_back(cur);
            if (cur.e == INVALID_ID) {
                wall = true;
                base = S.size();
            }
        };

        cubicalripser::parallel_blocks(
            n_chunks, n_chunks,
            [&](unsigned, size_t wb, size_t we) {
                for (size_t wi = wb; wi < we; ++wi) {
                    const size_t v_begin = std::min<size_t>(VH, wi * chunk);
                    const size_t v_end = std::min<size_t>(VH, v_begin + chunk);
                    if (v_begin >= v_end) continue;
                    // Keep stack and output vectors on the worker thread's own
                    // stack frame to avoid false sharing across vector headers.
                    std::vector<StackItem1D> S;
                    std::vector<PairRec1D> out_p;
                    std::vector<uint32_t> out_e;
                    S.reserve(64u);
                    out_p.reserve(std::min<size_t>((v_end - v_begin) / 3u + 16u, 16384u));
                    ScanFlags f;
                    size_t base = 0;
                    bool wall = (v_begin == 0u);
                    double prev_p = (!TCon || v_begin == 0u)
                        ? threshold
                        : pix_data[v_begin - 1u];
                    double cur_p = (v_begin < IH) ? pix_data[v_begin] : threshold;
                    uint64_t last_dt_bits = 0x7ff8000000000001ULL;
                    uint64_t last_ek = 0ULL;
                    double last_dt = 0.0;

                    const size_t edge_end = std::min<size_t>(v_end, EX_RANGE_X);
                    for (size_t idx = v_begin; idx < edge_end;) {
                        cubicalripser::check_interrupt(interrupt);
                        const size_t stop = std::min(edge_end, idx + kInterruptEdges);
                        for (; idx < stop; ++idx) {
                            const uint32_t v = static_cast<uint32_t>(idx);
                            f.irregular |= !(cur_p <= threshold);
                            double vb, dt;
                            double next_p;
                            if constexpr (!TCon) {
                                vb = cur_p;
                                next_p = pix_data[v + 1u];
                                dt = std::max(cur_p, next_p);
                            } else {
                                vb = std::min(std::min(threshold, prev_p), cur_p);
                                dt = cur_p;
                                next_p = (v + 1u < IH) ? pix_data[v + 1u] : threshold;
                            }
                            if (dt < threshold) {
                                uint64_t bits;
                                std::memcpy(&bits, &dt, sizeof(bits));
                                uint64_t ek;
                                if (bits == last_dt_bits) {
                                    ek = last_ek;
                                } else {
                                    if (f.integral) {
                                        int32_t val;
                                        if (try_int32(dt, val)) {
                                            f.least = std::min(f.least, val);
                                            f.greatest = std::max(f.greatest, val);
                                            if (static_cast<int64_t>(f.greatest) - f.least > 0xffff) {
                                                f.integral = false;
                                            }
                                        } else {
                                            f.integral = false;
                                        }
                                    }
                                    f.neg_zero = f.neg_zero || (bits == (1ULL << 63));
                                    f.pos_zero = f.pos_zero || (bits == 0ULL);
                                    ek = edge_key(dt);
                                    last_dt_bits = bits;
                                    last_ek = ek;
                                    last_dt = dt;
                                }
                                // In-place stack top update for non-emitting monotone steps
                                // (constant, ascending, and descending ramps).
                                if (S.size() == base + 1u) {
                                    StackItem1D& top = S[base];
                                    const double top_dt =
                                        (top.ek == last_ek) ? last_dt : dt_from_ek(top.ek);
                                    if (older_vert(top.b, top.v, vb, v) &&
                                        less_edge(top.ek, top.e, ek, v) &&
                                        vb == top_dt) {
                                        top.ek = ek;
                                        top.e = v;
                                        prev_p = cur_p;
                                        cur_p = next_p;
                                        continue;
                                    }
                                    if (wall &&
                                        older_vert(vb, v, top.b, top.v) &&
                                        top.b == top_dt) {
                                        top = {vb, ek, v, v};
                                        prev_p = cur_p;
                                        cur_p = next_p;
                                        continue;
                                    }
                                }
                                push_item({vb, ek, v, v}, S, base, wall, out_p, out_e);
                            } else {
                                push_item({vb, std::numeric_limits<uint64_t>::max(), v, INVALID_ID},
                                          S, base, wall, out_p, out_e);
                            }
                            prev_p = cur_p;
                            cur_p = next_p;
                        }
                    }
                    // Final boundary vertex (at most one: `v == EX_RANGE_X == VH - 1`),
                    // which has no outgoing edge (`e = INVALID_ID`).
                    for (size_t idx = std::max(v_begin, edge_end); idx < v_end; ++idx) {
                        const uint32_t v = static_cast<uint32_t>(idx);
                        if (v < IH) f.irregular |= !(cur_p <= threshold);
                        const double vb = TCon
                            ? ((v < IH) ? std::min(std::min(threshold, prev_p), cur_p)
                                        : std::min(threshold, prev_p))
                            : cur_p;
                        push_item({vb, std::numeric_limits<uint64_t>::max(), v, INVALID_ID},
                                  S, base, wall, out_p, out_e);
                        prev_p = cur_p;
                        cur_p = (v + 1u < IH) ? pix_data[v + 1u] : threshold;
                    }
                    if (S.capacity() > S.size() + 4096u) {
                        S.shrink_to_fit();
                    }
                    chunk_states[wi] = {std::move(S), base, wall};
                    chunk_pairs[wi] = std::move(out_p);
                    chunk_ess[wi] = std::move(out_e);
                    chunk_flags[wi] = f;
                }
            },
            interrupt);

        ScanFlags merged;
        for (const ScanFlags& f : chunk_flags) merged.merge(f);
        if (merged.irregular) return merged;

        if (n_chunks > 1u) {
            std::vector<PairRec1D> tail_p;
            std::vector<uint32_t> tail_e;
            // Drain any trailing chunks whose reduced stack already collapsed
            // to a single terminal barrier (`e == INVALID_ID`).  Each iteration
            // pushes only 1 item (at most `n_chunks - 1` pushes total), draining
            // damped ascending-minimum suffixes in place without allocating a
            // combined O(N) stack.
            unsigned last = n_chunks - 1u;
            while (last > 0u &&
                   chunk_states[last].S.size() == 1u &&
                   chunk_states[last].S[0].e == INVALID_ID) {
                auto& L = chunk_states[last - 1u];
                const StackItem1D item = chunk_states[last].S[0];
                std::vector<StackItem1D>().swap(chunk_states[last].S);
                push_item(item, L.S, L.base, L.wall, tail_p, tail_e);
                --last;
            }
            // Fold remaining chunks left-to-right into chunk 0 (`wall == true`),
            // visiting each surviving stack item once for strict O(N) total work
            // on growing oscillations as well.
            size_t rem_items = 0;
            for (unsigned i = 1u; i <= last; ++i) {
                rem_items += chunk_states[i].S.size();
            }
            if (rem_items > 65536u && tail_p.capacity() < tail_p.size() + rem_items) {
                tail_p.reserve(tail_p.size() + rem_items);
            }
            auto& L0 = chunk_states[0];
            size_t seen = 0;
            for (unsigned i = 1u; i <= last; ++i) {
                for (const StackItem1D& item : chunk_states[i].S) {
                    if (((seen++) & (kInterruptEdges - 1u)) == 0u) {
                        cubicalripser::check_interrupt(interrupt);
                    }
                    push_item(item, L0.S, L0.base, L0.wall, tail_p, tail_e);
                }
                std::vector<StackItem1D>().swap(chunk_states[i].S);
            }
            if (!tail_p.empty()) chunk_pairs.push_back(std::move(tail_p));
            if (!tail_e.empty()) chunk_ess.push_back(std::move(tail_e));
        }
        std::vector<StackItem1D>().swap(chunk_states[0].S);
        return merged;
    };

    uint32_t first_bucket = 0u;
    const bool guess_distinct = !try_uint_bucket(pix_data[0], 0xffffu, first_bucket);
    ScanFlags flags = guess_distinct ? run_scan(std::true_type{})
                                     : run_scan(std::false_type{});
    if (flags.irregular) return false;
    if (flags.neg_zero && flags.pos_zero && guess_distinct == flags.small_int()) {
        chunk_pairs.resize(n_chunks);
        chunk_ess.resize(n_chunks);
        flags = guess_distinct ? run_scan(std::false_type{})
                               : run_scan(std::true_type{});
        if (flags.irregular) return false;
    }
    std::vector<ChunkState1D>().swap(chunk_states);

    // Collect essential roots in ascending vertex index order in O(E) time:
    // `chunk_ess[0 .. n_chunks - 1]` are already ordered by chunk, and
    // `chunk_ess[n_chunks]` (if present) holds at most `n_chunks` boundary roots.
    std::vector<size_t> ess_off(n_chunks + 1u, 0u);
    for (unsigned wi = 0; wi < n_chunks; ++wi) {
        ess_off[wi + 1u] = ess_off[wi] + chunk_ess[wi].size();
    }
    const size_t local_ess = ess_off[n_chunks];
    const size_t stitch_ess = (chunk_ess.size() > n_chunks) ? chunk_ess[n_chunks].size() : 0u;
    const size_t E = local_ess + stitch_ess;

    struct EssResolved {
        double birth;
        uint32_t bx;
    };
    const unsigned ess_workers =
        cubicalripser::worker_count(static_cast<int>(workers), E, size_t{1} << 16);
    std::unique_ptr<EssResolved[]> ess_resolved(E ? new EssResolved[E] : nullptr);
    if (E > 0u) {
        std::unique_ptr<uint32_t[]> ess_verts(new uint32_t[E]);
        uint32_t* const ev = ess_verts.get();
        if (local_ess >= (size_t{1} << 16) && workers > 1u) {
            cubicalripser::parallel_blocks(
                n_chunks, std::min<unsigned>(workers, n_chunks),
                [&](unsigned, size_t wb, size_t we) {
                    for (size_t wi = wb; wi < we; ++wi) {
                        const auto& ce = chunk_ess[wi];
                        if (!ce.empty()) {
                            std::memcpy(ev + ess_off[wi], ce.data(),
                                        ce.size() * sizeof(uint32_t));
                        }
                        std::vector<uint32_t>().swap(chunk_ess[wi]);
                    }
                },
                interrupt);
        } else {
            for (unsigned wi = 0; wi < n_chunks; ++wi) {
                const auto& ce = chunk_ess[wi];
                if (!ce.empty()) {
                    std::memcpy(ev + ess_off[wi], ce.data(), ce.size() * sizeof(uint32_t));
                }
                std::vector<uint32_t>().swap(chunk_ess[wi]);
            }
        }
        if (stitch_ess > 0u) {
            auto& te = chunk_ess[n_chunks];
            std::sort(te.begin(), te.end());
            std::memcpy(ev + local_ess, te.data(), stitch_ess * sizeof(uint32_t));
            std::vector<uint32_t>().swap(te);
            std::inplace_merge(ev, ev + local_ess, ev + E);
        }
        EssResolved* const er_out = ess_resolved.get();
        cubicalripser::parallel_blocks(
            E, ess_workers,
            [&](unsigned, size_t b, size_t e) {
                for (size_t i = b; i < e; ++i) {
                    if (((i - b) & (kInterruptEdges - 1u)) == 0u) {
                        cubicalripser::check_interrupt(interrupt);
                    }
                    const uint32_t v = ev[i];
                    const double vb = vertex_birth(v);
                    er_out[i] = {vb, vertex_pixel(v, vb)};
                }
            },
            interrupt);
    }
    std::vector<std::vector<uint32_t>>().swap(chunk_ess);

    std::vector<size_t> vec_off(chunk_pairs.size() + 1u, 0u);
    uint32_t first_edge = 0u;
    bool have_first_edge = false;
    for (size_t ci = 0; ci < chunk_pairs.size(); ++ci) {
        vec_off[ci + 1u] = vec_off[ci] + chunk_pairs[ci].size();
        if (!have_first_edge && !chunk_pairs[ci].empty()) {
            first_edge = chunk_pairs[ci][0].edge;
            have_first_edge = true;
        }
    }
    const size_t M = vec_off.back();
    if (M == 0u) {
        if (!keep_pix) pix_storage.clear();
        if (E > 0u) {
            const size_t base_wp = writepairs.size();
            writepairs.reserve(base_wp + E);
            writepairs.resize(base_wp + E);
            WritePairs* const dst = writepairs.data() + base_wp;
            const EssResolved* const er_ro = ess_resolved.get();
            cubicalripser::parallel_blocks(
                E, ess_workers,
                [dst, er_ro, threshold, interrupt](unsigned, size_t b, size_t e) {
                    for (size_t i = b; i < e; ++i) {
                        if (((i - b) & (kInterruptEdges - 1u)) == 0u) {
                            cubicalripser::check_interrupt(interrupt);
                        }
                        dst[i] = WritePairs(0, er_ro[i].birth, threshold,
                                            er_ro[i].bx, 0u, 0u, 0u,
                                            NO_VOXEL, NO_VOXEL, NO_VOXEL, NO_VOXEL);
                    }
                },
                interrupt);
        }
        return true;
    }

    // Exclusive popcount prefix sum over `bitmap` maps every emitted death edge
    // to its ascending edge-index slot in O(1).
    std::vector<uint32_t> word_prefix(bitmap.size());
    uint32_t running = 0u;
    for (size_t w = 0; w < bitmap.size(); ++w) {
        if ((w & (kInterruptEdges - 1u)) == 0u) {
            cubicalripser::check_interrupt(interrupt);
        }
        word_prefix[w] = running;
        running += popcount64(bitmap[w]);
    }

    const unsigned sort_workers =
        cubicalripser::worker_count(static_cast<int>(workers), M, size_t{1} << 16);
    std::unique_ptr<SortKey[]> keys_a(new SortKey[M]);
    SortKey* const ka = keys_a.get();
    const uint64_t* const bmap_ro = bitmap.data();
    const uint32_t* const wpref_ro = word_prefix.data();
    const uint64_t r0 = double_to_radix(edge_birth(first_edge));
    std::vector<uint64_t> worker_diff(sort_workers, 0ULL);
    cubicalripser::parallel_blocks(
        M, sort_workers,
        [&](unsigned w, size_t b, size_t e) {
            if (b >= e) return;
            uint64_t local_diff = 0ULL;
            size_t ci = static_cast<size_t>(
                std::upper_bound(vec_off.begin(), vec_off.end(), b) - vec_off.begin() - 1);
            size_t pos = b;
            while (pos < e) {
                const auto& vec = chunk_pairs[ci];
                const size_t base_off = vec_off[ci];
                const size_t i_begin = pos - base_off;
                const size_t i_end = std::min(vec.size(), e - base_off);
                for (size_t i = i_begin; i < i_end; ++i) {
                    if (((i - i_begin) & (kInterruptEdges - 1u)) == 0u) {
                        cubicalripser::check_interrupt(interrupt);
                    }
                    const PairRec1D rec = vec[i];
                    const double dt = edge_birth(rec.edge);
                    local_diff |= (double_to_radix(dt) ^ r0);
                    const uint64_t low_mask = (uint64_t{1} << (rec.edge & 63u)) - 1ULL;
                    const uint32_t slot =
                        wpref_ro[rec.edge >> 6] + popcount64(bmap_ro[rec.edge >> 6] & low_mask);
                    ka[slot] = {dt, (static_cast<uint64_t>(rec.younger) << 32) | rec.edge};
                }
                pos += (i_end - i_begin);
                ++ci;
            }
            worker_diff[w] = local_diff;
        },
        interrupt);
    std::vector<std::vector<PairRec1D>>().swap(chunk_pairs);
    std::vector<uint64_t>().swap(bitmap);
    std::vector<uint32_t>().swap(word_prefix);
    uint64_t diff_bits = 0ULL;
    for (uint64_t d : worker_diff) diff_bits |= d;

    SortKey* sorted = ka;
    std::unique_ptr<SortKey[]> keys_b;
    if (M > 1u && diff_bits != 0ULL) {
        keys_b.reset(new SortKey[M]);
        const int64_t range = static_cast<int64_t>(flags.greatest) - flags.least;
        if (flags.neg_zero && flags.small_int()) {
            const int32_t hi = (flags.greatest <= 0xff) ? 0xff : 0xffff;
            sorted = counting_sort_raw(ka, keys_b.get(), M, 0, hi, sort_workers, interrupt);
        } else if (!flags.neg_zero && flags.integral && range <= 0xffff &&
                   range / 4 <= static_cast<int64_t>(M)) {
            sorted = counting_sort_raw(ka, keys_b.get(), M, flags.least, flags.greatest,
                                       sort_workers, interrupt);
        } else {
            sorted = radix_sort_raw(ka, keys_b.get(), M, sort_workers, interrupt, diff_bits);
        }
        if (sorted == ka) keys_b.reset();
        else keys_a.reset();
    }

    const unsigned out_workers = sort_workers;
    // Resolve birth values and creator/destroyer pixel coordinates so the pixel
    // buffer can be released before allocating `writepairs`.
    std::unique_ptr<double[]> births(new double[M]);
    double* const b_out = births.get();
    cubicalripser::parallel_blocks(
        M, out_workers,
        [&](unsigned, size_t b, size_t e) {
            for (size_t k = b; k < e; ++k) {
                if (((k - b) & (kInterruptEdges - 1u)) == 0u) {
                    cubicalripser::check_interrupt(interrupt);
                }
                const uint32_t younger = static_cast<uint32_t>(sorted[k].coord >> 32);
                const uint32_t edge = static_cast<uint32_t>(sorted[k].coord & 0xffffffffu);
                const double vb = vertex_birth(younger);
                const uint32_t bx = vertex_pixel(younger, vb);
                const uint32_t dx = edge_pixel(edge);
                b_out[k] = vb;
                sorted[k].coord = (static_cast<uint64_t>(bx) << 32) | dx;
            }
        },
        interrupt);

    if (!keep_pix) pix_storage.clear();

    const size_t base_wp = writepairs.size();
    const size_t total_add = M + E;
    writepairs.reserve(base_wp + total_add);
    writepairs.resize(base_wp + total_add);
    WritePairs* const dst = writepairs.data() + base_wp;
    cubicalripser::parallel_blocks(
        M, out_workers,
        [dst, sorted, b_out, interrupt](unsigned, size_t b, size_t e) {
            for (size_t k = b; k < e; ++k) {
                if (((k - b) & (kInterruptEdges - 1u)) == 0u) {
                    cubicalripser::check_interrupt(interrupt);
                }
                const uint32_t bx = static_cast<uint32_t>(sorted[k].coord >> 32);
                const uint32_t dx = static_cast<uint32_t>(sorted[k].coord & 0xffffffffu);
                dst[k] = WritePairs(0, b_out[k], sorted[k].t,
                                    bx, 0u, 0u, 0u,
                                    dx, 0u, 0u, 0u);
            }
        },
        interrupt);
    if (E > 0u) {
        const EssResolved* const er_ro = ess_resolved.get();
        WritePairs* const dst_ess = dst + M;
        cubicalripser::parallel_blocks(
            E, ess_workers,
            [dst_ess, er_ro, threshold, interrupt](unsigned, size_t b, size_t e) {
                for (size_t i = b; i < e; ++i) {
                    if (((i - b) & (kInterruptEdges - 1u)) == 0u) {
                        cubicalripser::check_interrupt(interrupt);
                    }
                    dst_ess[i] = WritePairs(0, er_ro[i].birth, threshold,
                                            er_ro[i].bx, 0u, 0u, 0u,
                                            NO_VOXEL, NO_VOXEL, NO_VOXEL, NO_VOXEL);
                }
            },
            interrupt);
    }
    return true;
}

// The computation.  Periodic is for a 2D grid with a periodic axis, along
// which there are as many vertices as squares and the last of each is
// adjacent to the first.  H_1 is then dual to H_0 of the squares on the torus
// the periodic axes form, times the other axis.  On a cylinder the outside
// has two components, one on each side; where they meet, a class is born that
// never dies.  On the torus there is no outside: the two classes that never
// die are born where the cycles of squares first span one more dimension of
// H_1 of the torus over F_2, and the class of the 2-torus is born when its
// last square enters.
template <bool Periodic>
void compute_PH_2d_impl(DenseCubicalGrids* dcg,
                        std::vector<WritePairs>& writepairs,
                        const Config& config,
                        bool h1_only) {
    const bool one_dim = (dcg->dim == 1);
    const bool tcon = config.tconstruction;
    const double threshold = dcg->threshold;
    const bool px = Periodic && (config.periodic & 1u) != 0;
    const bool py = Periodic && (config.periodic & 2u) != 0;

    const uint32_t IH = (tcon && !px) ? (dcg->ax - 1u) : dcg->ax;
    const uint32_t IW = one_dim ? 1u : ((tcon && !py) ? (dcg->ay - 1u) : dcg->ay);

    const uint32_t VH = (tcon && !px) ? (IH + 1u) : IH;
    const uint32_t VW = one_dim ? 1u : ((tcon && !py) ? (IW + 1u) : IW);
    const uint32_t SH = one_dim ? 0u : ((tcon || px) ? IH : (IH > 0 ? IH - 1u : 0u));
    const uint32_t SW = one_dim ? 0u : ((tcon || py) ? IW : (IW > 0 ? IW - 1u : 0u));

    // One worker count for the whole routine, sized from the pixel count.  All
    // threaded phases below are index-disjoint writes or a stable sort whose
    // partitioning does not depend on the worker count, so the emitted pairs
    // are identical for any value (1 keeps the original sequential code paths).
    const unsigned workers = cubicalripser::worker_count(
        config.num_threads, static_cast<size_t>(IH) * IW, size_t{1} << 16);

    DenseCubicalGrids::PlanarBuffer pix_storage;
    const double* pix_data = nullptr;
    if (!dcg->planar_fastpath_dense.empty()) {
        if (!config.representatives) {
            pix_storage.swap(dcg->planar_fastpath_dense);
            pix_data = pix_storage.data();
        } else {
            pix_data = dcg->planar_fastpath_dense.data();
        }
    } else {
        pix_storage.allocate(static_cast<size_t>(IH) * IW);
        double* const dst_pix = pix_storage.data();
        const auto& dense = *dcg->dense;
        for (uint32_t y = 0; y < IW; ++y) {
            if (y % 64u == 0) cubicalripser::check_interrupt(config.interrupt);
            for (uint32_t x = 0; x < IH; ++x) {
                dst_pix[static_cast<size_t>(x) + static_cast<size_t>(IH) * y] =
                    dense(x + 1, y + 1, 1);
            }
        }
        pix_data = pix_storage.data();
    }

    const uint32_t EX_RANGE_X = one_dim ? (tcon ? IH : (IH > 0 ? IH - 1u : 0u)) : SH;
    const uint32_t EX_RANGE_Y = one_dim ? 1u : (tcon ? VW : IW);
    const uint32_t EY_RANGE_X = one_dim ? 0u : (tcon ? VH : IH);
    const uint32_t EY_RANGE_Y = one_dim ? 0u : SW;

    const PlanarGrid<Periodic> g{pix_data, IH, IW, VH, VW, SH, SW,
                                 EX_RANGE_X, EX_RANGE_Y, EY_RANGE_X, EY_RANGE_Y,
                                 one_dim, tcon, px, py, threshold};
    auto pix_at = [&g](uint32_t x, uint32_t y) -> double { return g.pix_at(x, y); };

    const size_t nvert = static_cast<size_t>(VH) * VW;
    // Vertices, squares and the outside are numbered in 32 bits, and edge
    // coordinates are packed in 31 bits each.
    if (nvert > (static_cast<size_t>(INVALID_ID) - 2u) / 2u) {
        throw std::length_error("input too large for the 1D/2D computation (at most 2^31 - 2 vertices)");
    }
    if constexpr (!Periodic) {
        if (one_dim) {
            const bool handled = tcon
                ? compute_PH_1d<true>(pix_storage, pix_data, IH, threshold, workers,
                                      config.representatives, writepairs, config.interrupt)
                : compute_PH_1d<false>(pix_storage, pix_data, IH, threshold, workers,
                                       config.representatives, writepairs, config.interrupt);
            if (handled) return;
        }
    }
    const bool want_h0 = !h1_only;
    const bool want_h1 = !one_dim && (h1_only || config.maxdim >= 1);

    // Components of the outside: one around a grid without periodic axes, one
    // on each side of a cylinder, none around the torus.  They follow the
    // squares in the numbering (outside_id, and outside_id + 1 on the far side
    // of a cylinder), with births above every value.
    const bool torus = px && py;
    const uint32_t n_outside = !Periodic ? 1u : (torus ? 0u : 2u);
    const size_t nsq = static_cast<size_t>(SH) * SW;
    const bool scan_squares = !one_dim && nsq > 0;
    // Squares are numbered below sq_ids (see PlanarGrid).
    const size_t sq_ids = static_cast<size_t>(IH) * SW;
    const uint32_t outside_id = static_cast<uint32_t>(sq_ids);
    const uint32_t outside_far = Periodic ? outside_id + 1u : outside_id;

    // Per-worker results of the scans below.
    std::vector<ScanFlags> worker_flags(workers);
    auto merged_flags = [&]() {
        ScanFlags f;
        for (const ScanFlags& w : worker_flags) f.merge(w);
        std::fill(worker_flags.begin(), worker_flags.end(), ScanFlags{});
        return f;
    };

    // The pixel of square s whose value is its birth: under V the first
    // largest of its corners, in the order (x, y), (x+1, y), (x+1, y+1),
    // (x, y+1).
    auto square_pixel = [&](size_t s, uint32_t& bx, uint32_t& by) {
        const uint32_t sx = static_cast<uint32_t>(s % IH);
        const uint32_t sy = static_cast<uint32_t>(s / IH);
        bx = sx;
        by = sy;
        if (tcon) return;
        const uint32_t sx1 = g.next_x(sx);
        const uint32_t sy1 = g.next_y(sy);
        const double p00 = pix_at(sx, sy);
        const double p10 = pix_at(sx1, sy);
        const double p11 = pix_at(sx1, sy1);
        const double p01 = pix_at(sx, sy1);
        double mv = p00;
        if (p10 > mv) { mv = p10; bx = sx1; by = sy; }
        if (p11 > mv) { mv = p11; bx = sx1; by = sy1; }
        if (p01 > mv) { mv = p01; bx = sx; by = sy1; }
    };

    // Apparent pairs.  The H_0 sweep makes the larger (birth, vertex index) of
    // two components die at the edge joining them, and the H_1 sweep, going
    // down, the smaller (birth, square index), the outside being above every
    // square; edges are taken by birth, then by their place in the edge scan,
    // which is the order of the sort below (edges at the threshold come last;
    // the radix sort orders -0.0 before +0.0, the counting sort, used when
    // every birth below the threshold is an integer in [0, 65535], does not).
    //
    // A vertex v whose earliest edge e leads to an older vertex u is alone
    // until e, which makes it die there: (v, e) is an apparent pair of H_0.
    // A square s whose latest edge e leads to an older square or the outside
    // is alone until e in the descending sweep, and dies there: (s, e) is an
    // apparent pair of H_1.  Both have zero persistence (e's birth is v's,
    // resp. s's: a V-construction edge is born with its later vertex and a
    // square with its latest edge, and dually under T), so they are never
    // emitted, and their unions can be made before the sweeps: v (s) joins
    // the tree of u (s') as a child, younger than its parent, so every root is
    // still the oldest cell of its tree, and until e no edge reaches v (s), so
    // the components the sweeps see keep their oldest cells.
    //
    // Neither sweep needs these edges.  An edge of a square's apparent pair
    // closes a cycle in the H_0 sweep: the square's three other edges come
    // before it.  An edge of a vertex's apparent pair closes a cycle of
    // squares in the H_1 sweep: the faces around the vertex are joined by its
    // other edges, which come after it; on the torus that cycle goes once
    // around a vertex and has no winding.  So the sweeps take only the edges
    // in neither kind of pair, the critical edges, and give the same pairs in
    // the same order.  (An edge cannot be in both: one kind closes a cycle in
    // the H_0 sweep and the other joins two components there.)
    std::vector<uint32_t> v_parent(want_h0 ? nvert : 0u);
    std::vector<uint8_t> v_pair(nvert);
    std::vector<uint32_t> s_parent;
    std::vector<uint8_t> s_pair;
    // On the torus: the winding parity (bit 0 for x, bit 1 for y) of the
    // path from each square to its parent, kept until both classes that
    // never die are found (see compute_h1_pairs).
    std::vector<uint8_t> s_parity;
    if (scan_squares) {
        s_pair.resize(sq_ids);
    }
    if (want_h1) {
        s_parent.resize(sq_ids + n_outside);
        for (uint32_t k = 0; k < n_outside; ++k) s_parent[sq_ids + k] = outside_id + k;
        if constexpr (Periodic) {
            if (torus) s_parity.resize(sq_ids);
        }
    }

    // `zero_distinct` orders -0.0 before +0.0 (radix sort) or not (counting
    // sort).  Returns the flags of the edge births the sort sees, each
    // edge counted once, at the vertex it leaves.
    auto find_apparent_pairs = [&](auto zero_distinct, auto keep_vpar) -> ScanFlags {
        constexpr bool KeepVPar = decltype(keep_vpar)::value;
        const double thr = threshold;
        auto edge_key = [thr, zero_distinct](double t) -> uint64_t {
            if (t >= thr) return std::numeric_limits<uint64_t>::max();
            uint64_t u;
            std::memcpy(&u, &t, sizeof(u));
            if (!decltype(zero_distinct)::value && u == (1ULL << 63)) u = 0;  // -0.0 as +0.0
            // double_to_radix without a branch on the sign.
            return u ^ ((0u - (u >> 63)) | (1ULL << 63));
        };

        uint32_t* const vpar = KeepVPar ? v_parent.data() : nullptr;
        uint8_t* const vpair = v_pair.data();
        ScanFlags* const flags = worker_flags.data();
        cubicalripser::Interrupt* const intr = config.interrupt;
        cubicalripser::parallel_blocks(
            nvert, workers,
            [g, vpar, vpair, flags, edge_key, intr](
                unsigned w, size_t begin, size_t end) {
                ScanFlags f;
                auto note = [&f, &g](double t) {
                    if (!(t < g.threshold)) {
                        // In 2D without a threshold below DBL_MAX, the edges
                        // at the threshold were sorted with the others, and
                        // their births, DBL_MAX or inf, are not integers in
                        // [0, 65535]; 1D input always left them out.
                        if (!g.one_dim && !(g.threshold < DBL_MAX)) f.integral = false;
                        return;
                    }
                    if (f.integral) {
                        int32_t value;
                        if (try_int32(t, value)) {
                            f.least = std::min(f.least, value);
                            f.greatest = std::max(f.greatest, value);
                            if (static_cast<int64_t>(f.greatest) - f.least > 0xffff) {
                                f.integral = false;
                            }
                        } else {
                            f.integral = false;
                        }
                    }
                    uint64_t u;
                    std::memcpy(&u, &t, sizeof(u));
                    f.neg_zero = f.neg_zero || (u == (1ULL << 63));
                    f.pos_zero = f.pos_zero || (u == 0ULL);
                };
                // v is paired with `other`, across edge `which`, if it is the
                // younger: of births b (its own) and c, or then of index.
                auto settle = [&](uint32_t self, uint32_t other, uint8_t which, double b, double c) {
                    const bool paired = b > c || (!(b < c) && self > other);
                    if constexpr (KeepVPar) vpar[self] = paired ? other : self;
                    vpair[self] = paired ? which : V_NONE;
                };
                // Vertices off the border, whose four edges (two in 1D) and
                // their pixels all exist without wrapping: their places in the
                // scan are in the order x-edge to v, x-edge from v, y-edge to
                // v, y-edge from v, so the earliest edge is the first of
                // smallest key, and the edge births are read straight from
                // the pixels.  (x, y) is the pixel of vertex v under V, and
                // the pixel below and right of it under T.
                const int32_t step[5] = {0, 1, -1, static_cast<int32_t>(g.VH),
                                         -static_cast<int32_t>(g.VH)};
                const int32_t step_x[5] = {0, 1, -1, 0, 0};
                const int32_t step_y[5] = {0, 0, 0, 1, -1};
                auto inner_row = [&](auto tc, uint32_t xa, uint32_t xb, uint32_t vy) {
                    constexpr bool TC = decltype(tc)::value;
                    const std::ptrdiff_t W = static_cast<std::ptrdiff_t>(g.IH);
                    const double* p = g.pix + xa + static_cast<size_t>(g.IH) * vy;
                    uint32_t self = g.vx_lin(xa, vy);
                    for (uint32_t x = xa; x < xb; ++x, ++p, ++self) {
                        double t_xto, t_xfrom, t_yto = 0.0, t_yfrom = 0.0, b;
                        if constexpr (TC) {
                            // b as in t_vertex_birth.
                            b = g.threshold;
                            if (g.one_dim) {
                                t_xto = p[-1];
                                t_xfrom = p[0];
                                b = std::min(b, p[-1]);
                            } else {
                                const double pmm = p[-W - 1], p0m = p[-W], pm0 = p[-1];
                                t_xto = std::min(pmm, pm0);
                                t_xfrom = std::min(p0m, p[0]);
                                t_yto = std::min(pmm, p0m);
                                t_yfrom = std::min(pm0, p[0]);
                                b = std::min(b, pmm);
                                b = std::min(b, p0m);
                                b = std::min(b, pm0);
                            }
                            b = std::min(b, p[0]);
                        } else {
                            const double p00 = p[0];
                            t_xto = std::max(p[-1], p00);
                            t_xfrom = std::max(p00, p[1]);
                            if (!g.one_dim) {
                                t_yto = std::max(p[-W], p00);
                                t_yfrom = std::max(p00, p[W]);
                            }
                            b = p00;
                        }
                        f.irregular |= !(p[0] <= g.threshold);  // pixel (x, y)
                        note(t_xfrom);
                        uint64_t k = edge_key(t_xto);
                        uint8_t which = V_XTO;
                        uint64_t k1 = edge_key(t_xfrom);
                        bool lt = k1 < k;
                        k = lt ? k1 : k;
                        which = lt ? static_cast<uint8_t>(V_XFROM) : which;
                        if (!g.one_dim) {
                            note(t_yfrom);
                            k1 = edge_key(t_yto);
                            lt = k1 < k;
                            k = lt ? k1 : k;
                            which = lt ? static_cast<uint8_t>(V_YTO) : which;
                            k1 = edge_key(t_yfrom);
                            lt = k1 < k;
                            which = lt ? static_cast<uint8_t>(V_YFROM) : which;
                        }
                        const uint32_t other = self + static_cast<uint32_t>(step[which]);
                        const double c = TC ? g.t_vertex_birth(x + static_cast<uint32_t>(step_x[which]),
                                                               vy + static_cast<uint32_t>(step_y[which]))
                                            : g.pix[other];
                        settle(self, other, which, b, c);
                    }
                };
                // The other vertices, in general: the earliest edge at v, by
                // (key, place in the scan).
                auto visit = [&](uint32_t vx, uint32_t vy) {
                    uint64_t best_key = std::numeric_limits<uint64_t>::max();
                    uint64_t best_index = std::numeric_limits<uint64_t>::max();
                    uint32_t best_other = 0;
                    uint8_t best = V_NONE;
                    auto consider = [&](double t, uint64_t index, uint32_t other, uint8_t which) {
                        const uint64_t k = edge_key(t);
                        if (k < best_key || (k == best_key && index < best_index)) {
                            best_key = k;
                            best_index = index;
                            best_other = other;
                            best = which;
                        }
                    };
                    if (vx < g.EX_RANGE_X) {
                        const double t = g.x_edge_birth(vx, vy);
                        note(t);
                        consider(t, g.x_index(vx, vy), g.vx_lin(g.next_x(vx), vy), V_XFROM);
                    }
                    if (g.px || vx > 0) {
                        const uint32_t ex = g.prev_x(vx);
                        consider(g.x_edge_birth(ex, vy), g.x_index(ex, vy), g.vx_lin(ex, vy), V_XTO);
                    }
                    if (!g.one_dim) {
                        if (vy < g.EY_RANGE_Y) {
                            const double t = g.y_edge_birth(vx, vy);
                            note(t);
                            consider(t, g.y_index(vx, vy), g.vx_lin(vx, g.next_y(vy)), V_YFROM);
                        }
                        if (g.py || vy > 0) {
                            const uint32_t ey = g.prev_y(vy);
                            consider(g.y_edge_birth(vx, ey), g.y_index(vx, ey), g.vx_lin(vx, ey), V_YTO);
                        }
                    }
                    const uint32_t self = g.vx_lin(vx, vy);
                    if (vx < g.IH && vy < g.IW) f.irregular |= !(g.pix_at(vx, vy) <= g.threshold);
                    if (best != V_NONE) {
                        const double b = g.tcon ? g.t_vertex_birth(vx, vy) : g.pix[self];
                        settle(self, best_other, best, b, g.vertex_birth(best_other));
                    } else {
                        if constexpr (KeepVPar) vpar[self] = self;
                        vpair[self] = V_NONE;
                    }
                };
                uint32_t vx = static_cast<uint32_t>(begin % g.VH);
                uint32_t vy = static_cast<uint32_t>(begin / g.VH);
                size_t v = begin;
                size_t next_check = begin;
                while (v < end) {
                    if (v >= next_check) {
                        cubicalripser::check_interrupt(intr);
                        next_check = v + kInterruptEdges;
                    }
                    // This row's part of the block, its inner part [xa, xb),
                    // and the rest by the general code below.
                    const uint32_t row_end = static_cast<uint32_t>(
                        std::min<size_t>(g.VH, vx + (end - v)));
                    uint32_t xa = row_end, xb = row_end;
                    if (g.VH >= 3u && (g.one_dim || (vy >= 1u && vy + 2u <= g.VW))) {
                        xa = std::min(std::max(vx, 1u), row_end);
                        xb = std::max(std::min(row_end, g.VH - 1u), xa);
                    }
                    for (uint32_t x = vx; x < row_end; ++x) {
                        if (x == xa && xa < xb) {
                            if (g.tcon) inner_row(std::true_type{}, xa, xb, vy);
                            else inner_row(std::false_type{}, xa, xb, vy);
                            x = xb - 1u;
                            continue;
                        }
                        visit(x, vy);
                    }
                    v += row_end - vx;
                    vx = 0;
                    ++vy;
                }
                flags[w].merge(f);
            },
            intr);

        if (!scan_squares) return merged_flags();

        uint32_t* const spar = want_h1 ? s_parent.data() : nullptr;
        uint8_t* const spair = s_pair.data();
        uint8_t* const sparity = s_parity.empty() ? nullptr : s_parity.data();
        const uint32_t near_id = outside_id;
        const uint32_t far_id = outside_far;
        cubicalripser::parallel_blocks(
            nsq, workers,
            [g, spar, spair, sparity, edge_key, near_id, far_id, intr](
                unsigned, size_t begin, size_t end) {
                const uint32_t nsq_ = near_id;
                // In general: the latest edge of s, by (key, place in the
                // scan), and the square (or outside) beyond it.
                auto visit = [&](uint32_t sx, uint32_t sy) {
                    const uint32_t sx1 = g.next_x(sx);
                    const uint32_t sy1 = g.next_y(sy);
                    uint64_t best_key = 0;
                    uint64_t best_index = 0;
                    uint32_t best_other = 0;
                    uint8_t best = S_NONE;
                    auto consider = [&](double t, uint64_t index, uint32_t other, uint8_t which) {
                        const uint64_t k = edge_key(t);
                        if (best == S_NONE || k > best_key || (k == best_key && index > best_index)) {
                            best_key = k;
                            best_index = index;
                            best_other = other;
                            best = which;
                        }
                    };
                    consider(g.x_edge_birth(sx, sy), g.x_index(sx, sy),
                             g.has_above(sy) ? g.sq_lin(sx, g.prev_y(sy)) : near_id, S_XNEAR);
                    consider(g.x_edge_birth(sx, sy1), g.x_index(sx, sy1),
                             g.has_below(sy1) ? g.sq_lin(sx, sy1) : far_id, S_XFAR);
                    consider(g.y_edge_birth(sx, sy), g.y_index(sx, sy),
                             g.has_left(sx) ? g.sq_lin(g.prev_x(sx), sy) : near_id, S_YNEAR);
                    consider(g.y_edge_birth(sx1, sy), g.y_index(sx1, sy),
                             g.has_right(sx1) ? g.sq_lin(sx1, sy) : far_id, S_YFAR);
                    const uint32_t self = g.sq_lin(sx, sy);
                    const double b = g.square_birth(self);
                    const double c = best_other < nsq_
                        ? g.square_birth(best_other) : std::numeric_limits<double>::infinity();
                    const bool paired = b < c || (!(b > c) && self < best_other);
                    if (spar != nullptr) spar[self] = paired ? best_other : self;
                    spair[self] = paired ? best : S_NONE;
                    if (sparity != nullptr) {
                        // The parity of the step across the edge: an x-edge in
                        // row 0 joins the last row of squares to the first, a
                        // y-edge in column 0 the last column to the first.
                        uint8_t step = 0;
                        if (paired) {
                            if (best == S_XNEAR) step = (sy == 0) ? 2u : 0u;
                            else if (best == S_XFAR) step = (sy1 == 0) ? 2u : 0u;
                            else if (best == S_YNEAR) step = (sx == 0) ? 1u : 0u;
                            else step = (sx1 == 0) ? 1u : 0u;
                        }
                        sparity[self] = step;
                    }
                };
                // Squares off the border, whose four neighbours are squares
                // reached without wrapping: their edges' places in the scan
                // are in the order near x-edge, far x-edge, near y-edge, far
                // y-edge, so the latest edge is the last of largest key, and
                // the edge births are read straight from the pixels.  (x, y)
                // is the first corner of square s under V and its pixel under
                // T; no step across an edge wraps.
                const int32_t step[5] = {0, -static_cast<int32_t>(g.IH), static_cast<int32_t>(g.IH),
                                         -1, 1};
                auto inner_row = [&](auto tc, uint32_t xa, uint32_t xb, uint32_t sy) {
                    constexpr bool TC = decltype(tc)::value;
                    const std::ptrdiff_t W = static_cast<std::ptrdiff_t>(g.IH);
                    const double* p = g.pix + xa + static_cast<size_t>(g.IH) * sy;
                    uint32_t self = g.sq_lin(xa, sy);
                    for (uint32_t x = xa; x < xb; ++x, ++p, ++self) {
                        double t_xnear, t_xfar, t_ynear, t_yfar, b;
                        if constexpr (TC) {
                            const double p00 = p[0];
                            t_xnear = std::min(p[-W], p00);
                            t_xfar = std::min(p00, p[W]);
                            t_ynear = std::min(p[-1], p00);
                            t_yfar = std::min(p00, p[1]);
                            b = p00;
                        } else {
                            const double p00 = p[0], p10 = p[1], p01 = p[W], p11 = p[W + 1];
                            t_xnear = std::max(p00, p10);
                            t_xfar = std::max(p01, p11);
                            t_ynear = std::max(p00, p01);
                            t_yfar = std::max(p10, p11);
                            b = p00;  // as square_birth
                            b = p10 > b ? p10 : b;
                            b = p11 > b ? p11 : b;
                            b = p01 > b ? p01 : b;
                        }
                        uint64_t k = edge_key(t_xnear);
                        uint8_t which = S_XNEAR;
                        uint64_t k1 = edge_key(t_xfar);
                        bool ge = k1 >= k;
                        k = ge ? k1 : k;
                        which = ge ? static_cast<uint8_t>(S_XFAR) : which;
                        k1 = edge_key(t_ynear);
                        ge = k1 >= k;
                        k = ge ? k1 : k;
                        which = ge ? static_cast<uint8_t>(S_YNEAR) : which;
                        k1 = edge_key(t_yfar);
                        ge = k1 >= k;
                        which = ge ? static_cast<uint8_t>(S_YFAR) : which;
                        const uint32_t other = self + static_cast<uint32_t>(step[which]);
                        const double c = g.square_birth(other);
                        const bool paired = b < c || (!(b > c) && self < other);
                        if (spar != nullptr) spar[self] = paired ? other : self;
                        spair[self] = paired ? which : S_NONE;
                        if (sparity != nullptr) sparity[self] = 0;
                    }
                };
                uint32_t sx = static_cast<uint32_t>(begin % g.SH);
                uint32_t sy = static_cast<uint32_t>(begin / g.SH);
                size_t s = begin;
                size_t next_check = begin;
                while (s < end) {
                    if (s >= next_check) {
                        cubicalripser::check_interrupt(intr);
                        next_check = s + kInterruptEdges;
                    }
                    const uint32_t row_end = static_cast<uint32_t>(
                        std::min<size_t>(g.SH, sx + (end - s)));
                    uint32_t xa = row_end, xb = row_end;
                    if (g.SH >= 3u && sy >= 1u && sy + 2u <= g.SW) {
                        xa = std::min(std::max(sx, 1u), row_end);
                        xb = std::max(std::min(row_end, g.SH - 1u), xa);
                    }
                    for (uint32_t x = sx; x < row_end; ++x) {
                        if (x == xa && xa < xb) {
                            if (g.tcon) inner_row(std::true_type{}, xa, xb, sy);
                            else inner_row(std::false_type{}, xa, xb, sy);
                            x = xb - 1u;
                            continue;
                        }
                        visit(x, sy);
                    }
                    s += row_end - sx;
                    sx = 0;
                    ++sy;
                }
            },
            intr);
        return merged_flags();
    };

    // The comparison of the scan must be the sort's, which is known only once
    // every edge birth has been seen; guess it from the first pixel (integer
    // images sort by counting), and scan again in the rare case that the guess
    // was wrong where it matters: a birth of -0.0 under the other sort.
    auto run_apparent_scan = [&](auto zero_distinct) -> ScanFlags {
        return want_h0 ? find_apparent_pairs(zero_distinct, std::true_type{})
                       : find_apparent_pairs(zero_distinct, std::false_type{});
    };
    uint32_t first_bucket;
    const bool guess_distinct = !try_uint_bucket(pix_data[0], 0xffffu, first_bucket);
    ScanFlags flags = guess_distinct ? run_apparent_scan(std::true_type{})
                                     : run_apparent_scan(std::false_type{});
    if (!flags.irregular && flags.neg_zero && flags.pos_zero &&
        guess_distinct == flags.small_int()) {
        flags = guess_distinct ? run_apparent_scan(std::false_type{})
                               : run_apparent_scan(std::true_type{});
    }
    // With a pixel that is NaN or above the threshold, take every edge as
    // critical instead, which is the plain sweep over all edges.
    const bool all_critical = flags.irregular;
    if (all_critical) {
        std::iota(v_parent.begin(), v_parent.end(), 0u);
        std::fill(v_pair.begin(), v_pair.end(), V_NONE);
        std::iota(s_parent.begin(), s_parent.end(), 0u);
        std::fill(s_pair.begin(), s_pair.end(), S_NONE);
        std::fill(s_parity.begin(), s_parity.end(), uint8_t{0});
    }

    // The critical edges, in the order of the edge scan.  Edges at the
    // threshold never enter: H_0 stops before them and they give H_1 no pair,
    // but the dual union-find over the squares joins along them first.  They
    // stay out of the sort and are appended after it.  The sort is stable and
    // would have put them last in this same order, so the sequence is
    // unchanged and only the edges below the threshold are sorted.  Without
    // H_1 they are dropped, except before edges with a NaN birth, which the
    // H_0 sweep must not reach.
    const bool drop_at_threshold = one_dim || (!want_h1 && !all_critical);
    const bool split = !drop_at_threshold && threshold < DBL_MAX;
    const uint64_t n_xedges = static_cast<uint64_t>(EX_RANGE_X) * EX_RANGE_Y;
    const uint64_t n_edges = n_xedges + static_cast<uint64_t>(EY_RANGE_X) * EY_RANGE_Y;
    const bool use_squares = scan_squares;
    const uint8_t* const vpair = v_pair.data();
    const uint8_t* const spair = s_pair.data();
    cubicalripser::Interrupt* const intr = config.interrupt;
    // Calls emit(t, coord) for the critical edges in [begin, end) of the edge
    // scan.
    auto for_critical_edges = [g, vpair, spair, use_squares, n_xedges, intr](
                                  uint64_t begin, uint64_t end, auto&& emit) {
        // In general.
        auto visit_x = [&](uint32_t ex, uint32_t ey) {
            bool paired = vpair[g.vx_lin(ex, ey)] == V_XFROM ||
                          vpair[g.vx_lin(g.next_x(ex), ey)] == V_XTO;
            if (!paired && use_squares) {
                paired = (g.has_above(ey) && spair[g.sq_lin(ex, g.prev_y(ey))] == S_XFAR) ||
                         (g.has_below(ey) && spair[g.sq_lin(ex, ey)] == S_XNEAR);
            }
            if (!paired) emit(g.x_edge_birth(ex, ey), pack_edge_coord(0u, ex, ey));
        };
        auto visit_y = [&](uint32_t ex, uint32_t ey) {
            bool paired = vpair[g.vx_lin(ex, ey)] == V_YFROM ||
                          vpair[g.vx_lin(ex, g.next_y(ey))] == V_YTO;
            if (!paired && use_squares) {
                paired = (g.has_left(ex) && spair[g.sq_lin(g.prev_x(ex), ey)] == S_YFAR) ||
                         (g.has_right(ex) && spair[g.sq_lin(ex, ey)] == S_YNEAR);
            }
            if (!paired) emit(g.y_edge_birth(ex, ey), pack_edge_coord(1u, ex, ey));
        };
        // Edges off the border, whose vertices, squares and pixels are all
        // reached without wrapping: x-edges (ex, ey) with ex below the last
        // column and a square on both sides (in 1D: all but the last), y-edges
        // with ey below the last row and a square on both sides.
        auto inner_x = [&](auto tc, auto sq, uint32_t xa, uint32_t xb, uint32_t ey) {
            constexpr bool TC = decltype(tc)::value;
            constexpr bool SQ = decltype(sq)::value;
            const std::ptrdiff_t W = static_cast<std::ptrdiff_t>(g.IH);
            const std::ptrdiff_t SQ_DY = static_cast<std::ptrdiff_t>(g.IH);
            const double* p = g.pix + xa + static_cast<size_t>(g.IH) * ey;
            const uint8_t* va = vpair + g.vx_lin(xa, ey);
            const uint8_t* sa = SQ ? spair + g.sq_lin(xa, ey - 1u) : nullptr;
            for (uint32_t ex = xa; ex < xb; ++ex, ++p, ++va) {
                bool paired = (va[0] == V_XFROM) | (va[1] == V_XTO);
                if constexpr (SQ) {
                    paired |= (sa[0] == S_XFAR) | (sa[SQ_DY] == S_XNEAR);
                    ++sa;
                }
                if (paired) continue;
                double t;
                if constexpr (TC) t = g.one_dim ? p[0] : std::min(p[-W], p[0]);
                else t = std::max(p[0], p[1]);
                emit(t, pack_edge_coord(0u, ex, ey));
            }
        };
        auto inner_y = [&](auto tc, auto sq, uint32_t xa, uint32_t xb, uint32_t ey) {
            constexpr bool TC = decltype(tc)::value;
            constexpr bool SQ = decltype(sq)::value;
            const std::ptrdiff_t W = static_cast<std::ptrdiff_t>(g.IH);
            const std::ptrdiff_t VHs = static_cast<std::ptrdiff_t>(g.VH);
            const double* p = g.pix + xa + static_cast<size_t>(g.IH) * ey;
            const uint8_t* va = vpair + g.vx_lin(xa, ey);
            const uint8_t* sa = SQ ? spair + g.sq_lin(xa, ey) : nullptr;
            for (uint32_t ex = xa; ex < xb; ++ex, ++p, ++va) {
                bool paired = (va[0] == V_YFROM) | (va[VHs] == V_YTO);
                if constexpr (SQ) {
                    paired |= (sa[-1] == S_YFAR) | (sa[0] == S_YNEAR);
                    ++sa;
                }
                if (paired) continue;
                double t;
                if constexpr (TC) t = std::min(p[-1], p[0]);
                else t = std::max(p[0], p[W]);
                emit(t, pack_edge_coord(1u, ex, ey));
            }
        };
        auto inner = [&](auto inner_fn, uint32_t xa, uint32_t xb, uint32_t ey) {
            if (g.tcon) {
                if (use_squares) inner_fn(std::true_type{}, std::true_type{}, xa, xb, ey);
                else inner_fn(std::true_type{}, std::false_type{}, xa, xb, ey);
            } else {
                if (use_squares) inner_fn(std::false_type{}, std::true_type{}, xa, xb, ey);
                else inner_fn(std::false_type{}, std::false_type{}, xa, xb, ey);
            }
        };
        if (begin < n_xedges) {
            const uint64_t stop = std::min(end, n_xedges);
            uint32_t ex = static_cast<uint32_t>(begin % g.EX_RANGE_X);
            uint32_t ey = static_cast<uint32_t>(begin / g.EX_RANGE_X);
            uint64_t i = begin;
            uint64_t next_check = begin;
            while (i < stop) {
                if (i >= next_check) {
                    cubicalripser::check_interrupt(intr);
                    next_check = i + kInterruptEdges;
                }
                const uint32_t row_end = static_cast<uint32_t>(
                    std::min<uint64_t>(g.EX_RANGE_X, ex + (stop - i)));
                uint32_t xa = row_end, xb = row_end;
                if (g.one_dim || (ey >= 1u && ey < g.SW)) {
                    xa = ex;
                    xb = std::max(std::min(row_end, g.EX_RANGE_X - 1u), xa);
                }
                for (uint32_t x = ex; x < row_end; ++x) {
                    if (x == xa && xa < xb) {
                        inner(inner_x, xa, xb, ey);
                        x = xb - 1u;
                        continue;
                    }
                    visit_x(x, ey);
                }
                i += row_end - ex;
                ex = 0;
                ++ey;
            }
        }
        if (end > n_xedges) {
            const uint64_t start = std::max(begin, n_xedges) - n_xedges;
            const uint64_t stop = end - n_xedges;
            uint32_t ex = static_cast<uint32_t>(start % g.EY_RANGE_X);
            uint32_t ey = static_cast<uint32_t>(start / g.EY_RANGE_X);
            uint64_t i = start;
            uint64_t next_check = start;
            while (i < stop) {
                if (i >= next_check) {
                    cubicalripser::check_interrupt(intr);
                    next_check = i + kInterruptEdges;
                }
                const uint32_t row_end = static_cast<uint32_t>(
                    std::min<uint64_t>(g.EY_RANGE_X, ex + (stop - i)));
                uint32_t xa = row_end, xb = row_end;
                if (g.SH >= 2u && ey + 2u <= g.SW) {
                    xa = std::min(std::max(ex, 1u), row_end);
                    xb = std::max(std::min(row_end, g.SH), xa);
                }
                for (uint32_t x = ex; x < row_end; ++x) {
                    if (x == xa && xa < xb) {
                        inner(inner_y, xa, xb, ey);
                        x = xb - 1u;
                        continue;
                    }
                    visit_y(x, ey);
                }
                i += row_end - ex;
                ex = 0;
                ++ey;
            }
        }
    };

    std::vector<SortKey> edges;
    std::vector<SortKey> edges_at_threshold;
    if (workers <= 1) {
        // One pass.  Each paired cell takes one edge, and no edge is taken
        // twice (see above), so the critical edges are the others.
        size_t taken = 0;
        if (!all_critical) {
            taken = nvert - static_cast<size_t>(std::count(v_pair.begin(), v_pair.end(), uint8_t{V_NONE}));
            if (use_squares) {
                taken += sq_ids - static_cast<size_t>(std::count(s_pair.begin(), s_pair.end(), uint8_t{S_NONE}));
            }
        }
        edges.reserve(static_cast<size_t>(n_edges) - taken);
        for_critical_edges(0, n_edges, [&](double t, uint64_t coord) {
            if (t >= threshold) {
                if (split) edges_at_threshold.push_back({t, coord});
                else if (!drop_at_threshold) edges.push_back({t, coord});
            } else {
                edges.push_back({t, coord});
            }
        });
    } else {
        // Count per worker, then write each worker's edges at its offset, so
        // the order is that of the scan for any worker count.
        std::vector<size_t> below(workers + 1u, 0u), at(workers + 1u, 0u);
        size_t* const nb = below.data();
        size_t* const na = at.data();
        cubicalripser::parallel_blocks(
            static_cast<size_t>(n_edges), workers,
            [&for_critical_edges, nb, na, threshold, split, drop_at_threshold](
                unsigned w, size_t begin, size_t end) {
                size_t cb = 0, ca = 0;
                for_critical_edges(begin, end, [&](double t, uint64_t) {
                    if (t >= threshold) {
                        if (split) ++ca;
                        else if (!drop_at_threshold) ++cb;
                    } else {
                        ++cb;
                    }
                });
                nb[w + 1] = cb;
                na[w + 1] = ca;
            },
            intr);
        std::partial_sum(below.begin(), below.end(), below.begin());
        std::partial_sum(at.begin(), at.end(), at.begin());
        // With room for the edges at the threshold, added below.
        edges.reserve(below[workers] + at[workers]);
        edges.resize(below[workers]);
        edges_at_threshold.resize(at[workers]);
        SortKey* const out_below = edges.data();
        SortKey* const out_at = edges_at_threshold.data();
        cubicalripser::parallel_blocks(
            static_cast<size_t>(n_edges), workers,
            [&for_critical_edges, nb, na, out_below, out_at, threshold, split,
             drop_at_threshold](unsigned w, size_t begin, size_t end) {
                SortKey* ob = out_below + nb[w];
                SortKey* oa = out_at + na[w];
                for_critical_edges(begin, end, [&](double t, uint64_t coord) {
                    if (t >= threshold) {
                        if (split) *oa++ = {t, coord};
                        else if (!drop_at_threshold) *ob++ = {t, coord};
                    } else {
                        *ob++ = {t, coord};
                    }
                });
            },
            intr);
    }
    const size_t critical_vertices = (workers <= 1) ? 0u
        : static_cast<size_t>(std::count(v_pair.begin(), v_pair.end(), uint8_t{V_NONE}));
    const size_t critical_squares = (workers <= 1 || want_h0 || !use_squares) ? 0u
        : static_cast<size_t>(std::count(s_pair.begin(), s_pair.end(), uint8_t{S_NONE})) -
          (sq_ids - nsq);
    std::vector<uint8_t>().swap(v_pair);
    std::vector<uint8_t>().swap(s_pair);

    // The sort the full edge list would have had: counting when every birth
    // below the threshold is an integer in [0, 65535], radix otherwise (with
    // NaN, the critical edges are all the edges and decide it themselves).
    // They differ only in the order of -0.0 and +0.0.  Without a birth of
    // -0.0, count integers of either sign, unless there are so few edges for
    // their range that the radix sort is faster.
    const int64_t range = static_cast<int64_t>(flags.greatest) - flags.least;
    if (all_critical || (flags.neg_zero && flags.small_int())) {
        sort_keys_by_t(edges, workers, intr);
    } else if (!flags.neg_zero && flags.integral && range <= 0xffff &&
               range / 4 <= static_cast<int64_t>(edges.size())) {
        counting_sort_by_t(edges, flags.least, flags.greatest, workers, intr);
    } else {
        radix_sort_by_t(edges, workers, intr);
    }
    // Edges with a positive NaN birth (NaN input) sort after those at the
    // threshold; keep them last.
    size_t at = edges.size();
    while (at > 0 && std::isnan(edges[at - 1].t) && !std::signbit(edges[at - 1].t)) --at;
    edges.insert(edges.begin() + static_cast<std::ptrdiff_t>(at),
                 edges_at_threshold.begin(), edges_at_threshold.end());
    std::vector<SortKey>().swap(edges_at_threshold);

    auto creator_pixel = [&](uint64_t coord, uint32_t& cx, uint32_t& cy) {
        uint32_t etype, ex, ey;
        unpack_edge_coord(coord, etype, ex, ey);
        if (one_dim) {
            if (tcon) {
                cx = ex;
                cy = 0;
            } else {
                const double e0 = pix_at(ex, 0);
                const double e1 = pix_at(ex + 1, 0);
                if (e0 >= e1) { cx = ex; cy = 0; } else { cx = ex + 1; cy = 0; }
            }
            return;
        }
        if (etype == 0) {
            if (tcon) {
                const bool has_above = g.has_above(ey);
                const bool has_below = g.has_below(ey);
                if (has_below && has_above) {
                    const double pb = pix_at(ex, ey);
                    const double pa = pix_at(ex, g.prev_y(ey));
                    if (pb <= pa) { cx = ex; cy = ey; } else { cx = ex; cy = g.prev_y(ey); }
                } else if (has_below) {
                    cx = ex; cy = ey;
                } else {
                    cx = ex; cy = g.prev_y(ey);
                }
            } else {
                const double e0 = pix_at(ex, ey);
                const double e1 = pix_at(g.next_x(ex), ey);
                if (e0 >= e1) { cx = ex; cy = ey; } else { cx = g.next_x(ex); cy = ey; }
            }
        } else {
            if (tcon) {
                const bool has_left = g.has_left(ex);
                const bool has_right = g.has_right(ex);
                if (has_left && has_right) {
                    const double pr = pix_at(ex, ey);
                    const double pl = pix_at(g.prev_x(ex), ey);
                    if (pr <= pl) { cx = ex; cy = ey; } else { cx = g.prev_x(ex); cy = ey; }
                } else if (has_right) {
                    cx = ex; cy = ey;
                } else {
                    cx = g.prev_x(ex); cy = ey;
                }
            } else {
                const double e0 = pix_at(ex, ey);
                const double e1 = pix_at(ex, g.next_y(ey));
                if (e0 >= e1) { cx = ex; cy = ey; } else { cx = ex; cy = g.next_y(ey); }
            }
        }
    };

    auto vertex_parent_pixel = [&](uint32_t vx, uint32_t vy, double b,
                                   uint32_t& bx, uint32_t& by) {
        if (one_dim) {
            if (!tcon) {
                bx = vx;
                by = 0;
                return;
            }
            if (vx < IH && pix_at(vx, 0) == b) { bx = vx; by = 0; return; }
            if (vx > 0 && pix_at(vx - 1, 0) == b) { bx = vx - 1; by = 0; return; }
            bx = (vx == 0) ? 0u : vx - 1u;
            by = 0;
            return;
        }
        if (!tcon) {
            bx = vx;
            by = vy;
            return;
        }
        const bool left = px || vx > 0;
        const bool up = py || vy > 0;
        if (vx < IH && vy < IW && pix_at(vx, vy) == b) { bx = vx; by = vy; return; }
        if (left && vy < IW && pix_at(g.prev_x(vx), vy) == b) { bx = g.prev_x(vx); by = vy; return; }
        if (left && up && pix_at(g.prev_x(vx), g.prev_y(vy)) == b) { bx = g.prev_x(vx); by = g.prev_y(vy); return; }
        if (vx < IH && up && pix_at(vx, g.prev_y(vy)) == b) { bx = vx; by = g.prev_y(vy); return; }
        bx = (vx == 0) ? 0u : vx - 1u;
        by = (vy == 0) ? 0u : vy - 1u;
    };

    auto compute_h0_pairs = [&]() {
        std::vector<WritePairs> pairs;
        // A root is the oldest vertex of its component, so its birth is the
        // component's.

        for (size_t i = 0; i < edges.size(); ++i) {
            if (i % kInterruptEdges == 0) cubicalripser::check_interrupt(config.interrupt);
            const SortKey& e = edges[i];
            if (e.t >= threshold) break; // the rest never enter
            uint32_t etype, ex, ey;
            unpack_edge_coord(e.coord, etype, ex, ey);
            const uint32_t v1 = g.vx_lin(ex, ey);
            const uint32_t v2 = (etype == 0) ? g.vx_lin(g.next_x(ex), ey)
                                             : g.vx_lin(ex, g.next_y(ey));
            uint32_t r1 = uf_find(v_parent, v1);
            uint32_t r2 = uf_find(v_parent, v2);
            if (r1 == r2) continue;
            const double rb1 = g.vertex_birth(r1);
            const double rb2 = g.vertex_birth(r2);
            uint32_t younger;
            uint32_t older;
            if (rb1 > rb2) { younger = r1; older = r2; }
            else if (rb1 < rb2) { younger = r2; older = r1; }
            else { younger = (r1 > r2) ? r1 : r2; older = (younger == r1) ? r2 : r1; }
            const double b = (younger == r1) ? rb1 : rb2;
            const double d = e.t;
            if (b != d) {
                const uint32_t vx = younger % VH;
                const uint32_t vy = younger / VH;
                uint32_t bx, by, dx, dy;
                vertex_parent_pixel(vx, vy, b, bx, by);
                creator_pixel(e.coord, dx, dy);
                pairs.emplace_back(0, b, d,
                                   bx, by, 0u, 0u,
                                   dx, dy, 0u, 0u);
            }
            v_parent[younger] = older;
        }

        // The components left at the end never die; the threshold or values
        // at DBL_MAX can leave several.
        for (size_t i = 0; i < nvert; ++i) {
            if (v_parent[i] != static_cast<uint32_t>(i)) continue;
            const uint32_t vx = static_cast<uint32_t>(i % VH);
            const uint32_t vy = static_cast<uint32_t>(i / VH);
            const double b = tcon ? g.t_vertex_birth(vx, vy) : pix_data[i];
            if (!(b < threshold)) continue;
            uint32_t bx, by;
            vertex_parent_pixel(vx, vy, b, bx, by);
            pairs.emplace_back(0, b, threshold,
                               bx, by, 0u, 0u,
                               NO_VOXEL, NO_VOXEL, NO_VOXEL, NO_VOXEL);
        }
        std::vector<uint32_t>().swap(v_parent);
        return pairs;
    };

    // The working arrays are freed before the pairs are copied out.
    auto release_work = [&]() {
        std::vector<SortKey>().swap(edges);
        std::vector<uint32_t>().swap(v_parent);
        std::vector<uint32_t>().swap(s_parent);
        std::vector<uint8_t>().swap(s_parity);
        pix_storage.clear();
    };
    auto append = [&writepairs](std::vector<WritePairs>& pairs) {
        writepairs.insert(writepairs.end(), pairs.begin(), pairs.end());
        std::vector<WritePairs>().swap(pairs);
    };

    // As in H_0, a root's birth is its component's; the outside's is above
    // every value.
    auto square_root_birth = [&](uint32_t r) -> double {
        return r < outside_id ? g.square_birth(r) : std::numeric_limits<double>::infinity();
    };

    auto compute_h1_pairs = [&]() {
        std::vector<WritePairs> pairs;

        // On the torus: the parities of the two classes that never die,
        // basis[b] with highest bit b (s_parity holds those of the paths).
        uint8_t basis[2] = {0, 0};
        int classes = 0;
        // The parity of the step across an edge between its two squares: an
        // x-edge in row 0 joins the last row of squares to the first, and a
        // y-edge in column 0 the last column to the first.
        auto crossing = [](uint32_t etype, uint32_t ex, uint32_t ey) -> uint8_t {
            return etype == 0 ? (ey == 0 ? 2u : 0u) : (ex == 0 ? 1u : 0u);
        };

        for (size_t i = edges.size(); i-- > 0;) {
            if (i % kInterruptEdges == 0) cubicalripser::check_interrupt(config.interrupt);
            const SortKey& e = edges[i];
            uint32_t etype, ex, ey;
            unpack_edge_coord(e.coord, etype, ex, ey);
            uint32_t a, b;
            if (etype == 0) {
                a = g.has_above(ey) ? g.sq_lin(ex, g.prev_y(ey)) : outside_id;
                b = g.has_below(ey) ? g.sq_lin(ex, ey) : outside_far;
            } else {
                a = g.has_left(ex) ? g.sq_lin(g.prev_x(ex), ey) : outside_id;
                b = g.has_right(ex) ? g.sq_lin(ex, ey) : outside_far;
            }
            uint32_t r1, r2;
            uint8_t step = 0;
            bool winding = false;
            if constexpr (Periodic) winding = torus && classes < 2;
            if (winding) {
                uint8_t pa = 0, pb = 0;
                r1 = uf_find_parity(s_parent, s_parity, a, pa);
                r2 = uf_find_parity(s_parent, s_parity, b, pb);
                step = static_cast<uint8_t>(pa ^ pb ^ crossing(etype, ex, ey));
            } else {
                r1 = uf_find(s_parent, a);
                r2 = uf_find(s_parent, b);
            }
            if (r1 == r2) {
                // A cycle of squares; a new winding is the birth of a class
                // that never dies.
                if (winding && add_to_basis(basis, 2, step)) {
                    ++classes;
                    if (e.t < threshold) {
                        uint32_t cx, cy;
                        creator_pixel(e.coord, cx, cy);
                        pairs.emplace_back(1, e.t, threshold,
                                           cx, cy, 0u, 0u,
                                           NO_VOXEL, NO_VOXEL, NO_VOXEL, NO_VOXEL);
                    }
                }
                continue;
            }
            const double rb1 = square_root_birth(r1);
            const double rb2 = square_root_birth(r2);
            uint32_t younger;
            uint32_t older;
            if (rb1 < rb2) { younger = r1; older = r2; }
            else if (rb1 > rb2) { younger = r2; older = r1; }
            else { younger = (r1 < r2) ? r1 : r2; older = (younger == r1) ? r2 : r1; }
            const double bp = e.t;
            const double dp = (younger == r1) ? rb1 : rb2;
            if (bp != dp) {
                uint32_t cx, cy;
                creator_pixel(e.coord, cx, cy);
                if (dp < threshold) { // a square, not the outside
                    uint32_t dx, dy;
                    square_pixel(younger, dx, dy);
                    pairs.emplace_back(1, bp, dp,
                                       cx, cy, 0u, 0u,
                                       dx, dy, 0u, 0u);
                } else if (Periodic && younger >= outside_id) {
                    // The two sides of a cylinder meet: a class that never
                    // dies.
                    if (bp < threshold) {
                        pairs.emplace_back(1, bp, threshold,
                                           cx, cy, 0u, 0u,
                                           NO_VOXEL, NO_VOXEL, NO_VOXEL, NO_VOXEL);
                    }
                } else {
                    // The hole is never filled below the threshold.
                    pairs.emplace_back(1, bp, dp,
                                       cx, cy, 0u, 0u,
                                       NO_VOXEL, NO_VOXEL, NO_VOXEL, NO_VOXEL);
                }
            }
            if (winding) s_parity[younger] = step;
            s_parent[younger] = older;
        }
        std::vector<uint32_t>().swap(s_parent);
        std::vector<uint8_t>().swap(s_parity);
        return pairs;
    };

    struct H0DeferredResult {
        std::vector<PairRec> finite;
        std::vector<uint32_t> essential;
    };

    const size_t max_uf_nodes = !want_h0 ? (sq_ids + n_outside)
        : (want_h1 ? std::max(nvert, sq_ids + n_outside) : nvert);
    std::vector<uint32_t> scratch_par;
    std::unique_ptr<std::atomic<uint32_t>[]> first_cut_buf;
    auto init_parallel_scratch = [&]() {
        scratch_par.reserve(max_uf_nodes);
        first_cut_buf.reset(new std::atomic<uint32_t>[max_uf_nodes]);
    };
    auto release_parallel_scratch = [&]() {
        std::vector<uint32_t>().swap(scratch_par);
        first_cut_buf.reset();
    };

    auto run_h0_parallel = [&](size_t h0_end, const TileLayout& tiles) -> H0DeferredResult {
        compress_forest_reuse(v_parent, scratch_par, nullptr, nvert, workers,
                              config.interrupt);
        if (scratch_par.size() < nvert) scratch_par.resize(nvert);
        std::atomic<uint32_t>* const first_cut = first_cut_buf.get();
        uint32_t* const lpar_ptr = scratch_par.data();
        cubicalripser::parallel_blocks(
            nvert, workers,
            [&](unsigned, size_t b, size_t e) {
                for (size_t i = b; i < e; ++i) {
                    if ((i - b) % kInterruptEdges == 0) cubicalripser::check_interrupt(config.interrupt);
                    first_cut[i].store(INVALID_ID, std::memory_order_relaxed);
                    lpar_ptr[i] = static_cast<uint32_t>(i);
                }
            },
            config.interrupt);

        const uint32_t NT = tiles.nt;
        const uint32_t stride = NT + 1u;
        std::vector<uint32_t> hist(static_cast<size_t>(workers) * stride, 0u);
        const SortKey* const ed = edges.data();
        const uint32_t* const root_ro = v_parent.data();

        // Pass 1: count exact per-(worker, tile) edges & record first_cut on cut edges.
        cubicalripser::parallel_blocks(
            h0_end, workers,
            [&](unsigned w, size_t b, size_t e) {
                uint32_t* __restrict cnt = hist.data() + static_cast<size_t>(w) * stride;
                for (size_t i = b; i < e; ++i) {
                    if ((i - b) % kInterruptEdges == 0) cubicalripser::check_interrupt(config.interrupt);
                    uint32_t etype, ex, ey;
                    unpack_edge_coord(ed[i].coord, etype, ex, ey);
                    const uint32_t v1 = g.vx_lin(ex, ey);
                    const uint32_t v2 = (etype == 0) ? g.vx_lin(g.next_x(ex), ey)
                                                     : g.vx_lin(ex, g.next_y(ey));
                    const uint32_t ru = root_ro[v1];
                    const uint32_t rv = root_ro[v2];
                    if (ru == rv) continue;
                    const uint32_t tu = tiles.tile_of(ru);
                    const uint32_t tv = tiles.tile_of(rv);
                    if (tu == tv) {
                        ++cnt[tu];
                    } else {
                        const uint32_t step = static_cast<uint32_t>(i);
                        atomic_min_u32(first_cut[ru], step);
                        atomic_min_u32(first_cut[rv], step);
                        ++cnt[NT];
                    }
                }
            },
            config.interrupt);

        std::vector<size_t> tile_off(NT + 2u, 0u);
        size_t total_kept = 0;
        for (uint32_t t = 0; t <= NT; ++t) {
            tile_off[t] = total_kept;
            for (unsigned w = 0; w < workers; ++w) {
                uint32_t& slot = hist[static_cast<size_t>(w) * stride + t];
                const uint32_t c = slot;
                slot = static_cast<uint32_t>(total_kept);
                total_kept += c;
            }
        }
        tile_off[NT + 1u] = total_kept;

        std::vector<TileEdge> flat_edges(total_kept);
        TileEdge* const fe = flat_edges.data();
        cubicalripser::parallel_blocks(
            h0_end, workers,
            [&](unsigned w, size_t b, size_t e) {
                uint32_t* __restrict cur = hist.data() + static_cast<size_t>(w) * stride;
                for (size_t i = b; i < e; ++i) {
                    if ((i - b) % kInterruptEdges == 0) cubicalripser::check_interrupt(config.interrupt);
                    uint32_t etype, ex, ey;
                    unpack_edge_coord(ed[i].coord, etype, ex, ey);
                    const uint32_t v1 = g.vx_lin(ex, ey);
                    const uint32_t v2 = (etype == 0) ? g.vx_lin(g.next_x(ex), ey)
                                                     : g.vx_lin(ex, g.next_y(ey));
                    const uint32_t ru = root_ro[v1];
                    const uint32_t rv = root_ro[v2];
                    if (ru == rv) continue;
                    const uint32_t tu = tiles.tile_of(ru);
                    const uint32_t tv = tiles.tile_of(rv);
                    const uint32_t bucket = (tu == tv) ? tu : NT;
                    fe[cur[bucket]++] = {static_cast<uint32_t>(i), ru, rv};
                }
            },
            config.interrupt);

        auto h0_vertex_birth = [&](uint32_t r) -> double {
            if (!tcon) return pix_data[r];
            uint32_t ry, rx;
            tiles.div_gw.divmod(r, ry, rx);
            return g.t_vertex_birth(rx, ry);
        };

        std::vector<std::vector<PairRec>> tile_pairs(NT);
        std::vector<std::vector<TileEdge>> tile_def(NT);
        const unsigned tile_workers = std::min<unsigned>(workers, NT);
        cubicalripser::parallel_blocks(
            NT, tile_workers,
            [&](unsigned, size_t tb, size_t te) {
                for (size_t t = tb; t < te; ++t) {
                    cubicalripser::check_interrupt(config.interrupt);
                    auto& tp = tile_pairs[t];
                    auto& td = tile_def[t];
                    const size_t e_begin = tile_off[t];
                    const size_t e_end = tile_off[t + 1u];
                    tp.reserve((e_end - e_begin) / 2u + 16u);
                    for (size_t idx = e_begin; idx < e_end; ++idx) {
                        if ((idx - e_begin) % kInterruptEdges == 0) {
                            cubicalripser::check_interrupt(config.interrupt);
                        }
                        const TileEdge& ie = fe[idx];
                        const uint32_t lr1 = uf_find(scratch_par, ie.ru);
                        const uint32_t lr2 = uf_find(scratch_par, ie.rv);
                        if (lr1 == lr2) continue;
                        scratch_par[lr1] = lr2;

                        const uint32_t r1 = uf_find(v_parent, ie.ru);
                        const uint32_t r2 = uf_find(v_parent, ie.rv);
                        const uint32_t fc1 = first_cut[r1].load(std::memory_order_relaxed);
                        const uint32_t fc2 = first_cut[r2].load(std::memory_order_relaxed);
                        const bool u1 = (ie.step < fc1);
                        const bool u2 = (ie.step < fc2);
                        if (u1 && u2) {
                            const double rb1 = h0_vertex_birth(r1);
                            const double rb2 = h0_vertex_birth(r2);
                            uint32_t younger, older;
                            if (rb1 > rb2) { younger = r1; older = r2; }
                            else if (rb1 < rb2) { younger = r2; older = r1; }
                            else { younger = (r1 > r2) ? r1 : r2; older = (younger == r1) ? r2 : r1; }
                            const double b = (younger == r1) ? rb1 : rb2;
                            if (b != ed[ie.step].t) tp.push_back({ie.step, younger});
                            v_parent[younger] = older;
                            first_cut[older].store(std::min(fc1, fc2), std::memory_order_relaxed);
                        } else if (u1 != u2) {
                            const uint32_t ru_c = u1 ? r1 : r2;
                            const uint32_t rt_c = u1 ? r2 : r1;
                            const double bu = h0_vertex_birth(ru_c);
                            const double bt = h0_vertex_birth(rt_c);
                            if (bu > bt || (bu == bt && ru_c > rt_c)) {
                                if (bu != ed[ie.step].t) tp.push_back({ie.step, ru_c});
                                v_parent[ru_c] = rt_c;
                            } else {
                                first_cut[ru_c].store(ie.step, std::memory_order_relaxed);
                                td.push_back({ie.step, r1, r2});
                            }
                        } else {
                            td.push_back({ie.step, r1, r2});
                        }
                    }
                }
            },
            config.interrupt);
        if (!want_h1) release_parallel_scratch();

        const size_t cut_begin = tile_off[NT];
        const size_t cut_end = tile_off[NT + 1u];
        size_t rem_cnt = cut_end - cut_begin;
        for (uint32_t t = 0; t < NT; ++t) rem_cnt += tile_def[t].size();
        std::vector<TileEdge> rem;
        rem.reserve(rem_cnt);
        rem.insert(rem.end(), flat_edges.begin() + static_cast<std::ptrdiff_t>(cut_begin),
                   flat_edges.begin() + static_cast<std::ptrdiff_t>(cut_end));
        std::vector<TileEdge>().swap(flat_edges);
        for (uint32_t t = 0; t < NT; ++t) {
            rem.insert(rem.end(), tile_def[t].begin(), tile_def[t].end());
            std::vector<TileEdge>().swap(tile_def[t]);
        }

        radix_sort_u32(rem, workers, [](const TileEdge& x) { return x.step; }, config.interrupt);

        std::vector<PairRec> stitch_pairs;
        stitch_pairs.reserve(rem.size());
        for (size_t k = 0; k < rem.size(); ++k) {
            if (k % kInterruptEdges == 0) cubicalripser::check_interrupt(config.interrupt);
            const TileEdge& ie = rem[k];
            const uint32_t r1 = uf_find(v_parent, ie.ru);
            const uint32_t r2 = uf_find(v_parent, ie.rv);
            if (r1 == r2) continue;
            const double rb1 = h0_vertex_birth(r1);
            const double rb2 = h0_vertex_birth(r2);
            uint32_t younger, older;
            if (rb1 > rb2) { younger = r1; older = r2; }
            else if (rb1 < rb2) { younger = r2; older = r1; }
            else { younger = (r1 > r2) ? r1 : r2; older = (younger == r1) ? r2 : r1; }
            const double b = (younger == r1) ? rb1 : rb2;
            if (b != ed[ie.step].t) stitch_pairs.push_back({ie.step, younger});
            v_parent[younger] = older;
        }
        std::vector<TileEdge>().swap(rem);

        std::vector<std::vector<uint32_t>> ess_chunks(workers);
        const uint32_t* const vp_end = v_parent.data();
        cubicalripser::parallel_blocks(
            nvert, workers,
            [&](unsigned w, size_t b, size_t e) {
                auto& out = ess_chunks[w];
                for (size_t i = b; i < e; ++i) {
                    if ((i - b) % kInterruptEdges == 0) cubicalripser::check_interrupt(config.interrupt);
                    if (vp_end[i] != static_cast<uint32_t>(i)) continue;
                    uint32_t vy, vx;
                    tiles.div_gw.divmod(static_cast<uint32_t>(i), vy, vx);
                    const double birth = tcon ? g.t_vertex_birth(vx, vy) : pix_data[i];
                    if (birth < threshold) out.push_back(static_cast<uint32_t>(i));
                }
            },
            config.interrupt);
        std::vector<uint32_t>().swap(v_parent);

        H0DeferredResult res;
        size_t finite_pairs = stitch_pairs.size();
        for (uint32_t t = 0; t < NT; ++t) finite_pairs += tile_pairs[t].size();
        res.finite.resize(finite_pairs);
        size_t off = 0;
        std::copy(stitch_pairs.begin(), stitch_pairs.end(), res.finite.begin() + off);
        off += stitch_pairs.size();
        std::vector<PairRec>().swap(stitch_pairs);
        for (uint32_t t = 0; t < NT; ++t) {
            std::copy(tile_pairs[t].begin(), tile_pairs[t].end(), res.finite.begin() + off);
            off += tile_pairs[t].size();
            std::vector<PairRec>().swap(tile_pairs[t]);
        }
        radix_sort_u32(res.finite, workers, [](const PairRec& p) { return p.step; }, config.interrupt);

        size_t ess_cnt = 0;
        for (unsigned w = 0; w < workers; ++w) ess_cnt += ess_chunks[w].size();
        res.essential.reserve(ess_cnt);
        for (unsigned w = 0; w < workers; ++w) {
            res.essential.insert(res.essential.end(), ess_chunks[w].begin(), ess_chunks[w].end());
        }
        return res;
    };

    auto run_h1_parallel = [&](const TileLayout& tiles) -> std::vector<PairRec> {
        const size_t M = edges.size();
        const size_t n_nodes = sq_ids + n_outside;
        const bool use_torus_parity = Periodic && torus;

        compress_forest_reuse(s_parent, scratch_par, use_torus_parity ? &s_parity : nullptr,
                              n_nodes, workers, config.interrupt);
        if (scratch_par.size() < sq_ids) scratch_par.resize(sq_ids);
        std::atomic<uint32_t>* const first_cut = first_cut_buf.get();
        uint32_t* const lpar_ptr = scratch_par.data();
        cubicalripser::parallel_blocks(
            n_nodes, workers,
            [&](unsigned, size_t b, size_t e) {
                for (size_t i = b; i < e; ++i) {
                    if ((i - b) % kInterruptEdges == 0) cubicalripser::check_interrupt(config.interrupt);
                    first_cut[i].store(INVALID_ID, std::memory_order_relaxed);
                    if (i < sq_ids) lpar_ptr[i] = static_cast<uint32_t>(i);
                }
            },
            config.interrupt);

        auto crossing = [](uint32_t etype, uint32_t ex, uint32_t ey) -> uint8_t {
            return etype == 0 ? (ey == 0 ? 2u : 0u) : (ex == 0 ? 1u : 0u);
        };

        const uint32_t NT = tiles.nt;
        const uint32_t stride = NT + 1u;
        std::vector<uint32_t> hist(static_cast<size_t>(workers) * stride, 0u);
        const SortKey* const ed = edges.data();
        const uint32_t* const root_ro = s_parent.data();
        const uint8_t* const pty_ro = use_torus_parity ? s_parity.data() : nullptr;

        cubicalripser::parallel_blocks(
            M, workers,
            [&](unsigned w, size_t b, size_t e) {
                uint32_t* __restrict cnt = hist.data() + static_cast<size_t>(w) * stride;
                for (size_t s = b; s < e; ++s) {
                    if ((s - b) % kInterruptEdges == 0) cubicalripser::check_interrupt(config.interrupt);
                    const size_t i = M - 1u - s;
                    uint32_t etype, ex, ey;
                    unpack_edge_coord(ed[i].coord, etype, ex, ey);
                    uint32_t sq1, sq2;
                    if (etype == 0) {
                        sq1 = g.has_above(ey) ? g.sq_lin(ex, g.prev_y(ey)) : outside_id;
                        sq2 = g.has_below(ey) ? g.sq_lin(ex, ey) : outside_far;
                    } else {
                        sq1 = g.has_left(ex) ? g.sq_lin(g.prev_x(ex), ey) : outside_id;
                        sq2 = g.has_right(ex) ? g.sq_lin(ex, ey) : outside_far;
                    }
                    const uint32_t ru = root_ro[sq1];
                    const uint32_t rv = root_ro[sq2];
                    uint8_t ew = 0;
                    if constexpr (Periodic) {
                        if (use_torus_parity) {
                            ew = static_cast<uint8_t>(pty_ro[sq1] ^ pty_ro[sq2] ^ crossing(etype, ex, ey));
                        }
                    }
                    if (ru == rv && ew == 0) continue;
                    if (ew == 0 && ru < outside_id && rv < outside_id) {
                        const uint32_t tu = tiles.tile_of(ru);
                        const uint32_t tv = tiles.tile_of(rv);
                        if (tu == tv) {
                            ++cnt[tu];
                            continue;
                        }
                    }
                    const uint32_t step = static_cast<uint32_t>(s);
                    atomic_min_u32(first_cut[ru], step);
                    atomic_min_u32(first_cut[rv], step);
                    ++cnt[NT];
                }
            },
            config.interrupt);

        std::vector<size_t> tile_off(NT + 2u, 0u);
        size_t total_kept = 0;
        for (uint32_t t = 0; t <= NT; ++t) {
            tile_off[t] = total_kept;
            for (unsigned w = 0; w < workers; ++w) {
                uint32_t& slot = hist[static_cast<size_t>(w) * stride + t];
                const uint32_t c = slot;
                slot = static_cast<uint32_t>(total_kept);
                total_kept += c;
            }
        }
        tile_off[NT + 1u] = total_kept;

        std::vector<TileEdge> flat_edges(total_kept);
        TileEdge* const fe = flat_edges.data();
        cubicalripser::parallel_blocks(
            M, workers,
            [&](unsigned w, size_t b, size_t e) {
                uint32_t* __restrict cur = hist.data() + static_cast<size_t>(w) * stride;
                for (size_t s = b; s < e; ++s) {
                    if ((s - b) % kInterruptEdges == 0) cubicalripser::check_interrupt(config.interrupt);
                    const size_t i = M - 1u - s;
                    uint32_t etype, ex, ey;
                    unpack_edge_coord(ed[i].coord, etype, ex, ey);
                    uint32_t sq1, sq2;
                    if (etype == 0) {
                        sq1 = g.has_above(ey) ? g.sq_lin(ex, g.prev_y(ey)) : outside_id;
                        sq2 = g.has_below(ey) ? g.sq_lin(ex, ey) : outside_far;
                    } else {
                        sq1 = g.has_left(ex) ? g.sq_lin(g.prev_x(ex), ey) : outside_id;
                        sq2 = g.has_right(ex) ? g.sq_lin(ex, ey) : outside_far;
                    }
                    const uint32_t ru = root_ro[sq1];
                    const uint32_t rv = root_ro[sq2];
                    uint8_t ew = 0;
                    if constexpr (Periodic) {
                        if (use_torus_parity) {
                            ew = static_cast<uint8_t>(pty_ro[sq1] ^ pty_ro[sq2] ^ crossing(etype, ex, ey));
                        }
                    }
                    if (ru == rv && ew == 0) continue;
                    const uint32_t step = static_cast<uint32_t>(s);
                    if (ew == 0 && ru < outside_id && rv < outside_id) {
                        const uint32_t tu = tiles.tile_of(ru);
                        const uint32_t tv = tiles.tile_of(rv);
                        if (tu == tv) {
                            fe[cur[tu]++] = {step, ru, rv};
                            continue;
                        }
                    }
                    // On the torus n_outside == 0 so square IDs are < 2^31 - 2,
                    // leaving bit 31 free to carry the two bits of `ew`.
                    const uint32_t pru = ru | (static_cast<uint32_t>(ew & 1u) << 31);
                    const uint32_t prv = rv | (static_cast<uint32_t>((ew >> 1u) & 1u) << 31);
                    fe[cur[NT]++] = {step, pru, prv};
                }
            },
            config.interrupt);

        if (use_torus_parity) {
            std::fill(s_parity.begin(), s_parity.end(), uint8_t{0});
        }

        std::vector<std::vector<PairRec>> tile_pairs(NT);
        std::vector<std::vector<TileEdge>> tile_def(NT);
        const unsigned tile_workers = std::min<unsigned>(workers, NT);
        cubicalripser::parallel_blocks(
            NT, tile_workers,
            [&](unsigned, size_t tb, size_t te) {
                for (size_t t = tb; t < te; ++t) {
                    cubicalripser::check_interrupt(config.interrupt);
                    auto& tp = tile_pairs[t];
                    auto& td = tile_def[t];
                    const size_t e_begin = tile_off[t];
                    const size_t e_end = tile_off[t + 1u];
                    tp.reserve((e_end - e_begin) / 2u + 16u);
                    for (size_t idx = e_begin; idx < e_end; ++idx) {
                        if ((idx - e_begin) % kInterruptEdges == 0) {
                            cubicalripser::check_interrupt(config.interrupt);
                        }
                        const TileEdge& ie = fe[idx];
                        const uint32_t lr1 = uf_find(scratch_par, ie.ru);
                        const uint32_t lr2 = uf_find(scratch_par, ie.rv);
                        if (lr1 == lr2) continue;
                        scratch_par[lr1] = lr2;

                        const uint32_t r1 = uf_find(s_parent, ie.ru);
                        const uint32_t r2 = uf_find(s_parent, ie.rv);
                        const uint32_t fc1 = first_cut[r1].load(std::memory_order_relaxed);
                        const uint32_t fc2 = first_cut[r2].load(std::memory_order_relaxed);
                        const bool u1 = (ie.step < fc1);
                        const bool u2 = (ie.step < fc2);
                        if (u1 && u2) {
                            const double rb1 = g.square_birth(r1);
                            const double rb2 = g.square_birth(r2);
                            uint32_t younger, older;
                            if (rb1 < rb2) { younger = r1; older = r2; }
                            else if (rb1 > rb2) { younger = r2; older = r1; }
                            else { younger = (r1 < r2) ? r1 : r2; older = (younger == r1) ? r2 : r1; }
                            const double bp = ed[M - 1u - ie.step].t;
                            const double dp = (younger == r1) ? rb1 : rb2;
                            if (bp != dp) tp.push_back({ie.step, younger});
                            s_parent[younger] = older;
                            first_cut[older].store(std::min(fc1, fc2), std::memory_order_relaxed);
                        } else if (u1 != u2) {
                            const uint32_t ru_c = u1 ? r1 : r2;
                            const uint32_t rt_c = u1 ? r2 : r1;
                            const double bu = g.square_birth(ru_c);
                            const double bt = g.square_birth(rt_c);
                            if (bu < bt || (bu == bt && ru_c < rt_c)) {
                                const double bp = ed[M - 1u - ie.step].t;
                                if (bp != bu) tp.push_back({ie.step, ru_c});
                                s_parent[ru_c] = rt_c;
                            } else {
                                first_cut[ru_c].store(ie.step, std::memory_order_relaxed);
                                td.push_back({ie.step, r1, r2});
                            }
                        } else {
                            td.push_back({ie.step, r1, r2});
                        }
                    }
                }
            },
            config.interrupt);

        release_parallel_scratch();

        const size_t cut_begin = tile_off[NT];
        const size_t cut_end = tile_off[NT + 1u];
        size_t rem_cnt = cut_end - cut_begin;
        for (uint32_t t = 0; t < NT; ++t) rem_cnt += tile_def[t].size();
        std::vector<TileEdge> rem;
        rem.reserve(rem_cnt);
        rem.insert(rem.end(), flat_edges.begin() + static_cast<std::ptrdiff_t>(cut_begin),
                   flat_edges.begin() + static_cast<std::ptrdiff_t>(cut_end));
        std::vector<TileEdge>().swap(flat_edges);
        for (uint32_t t = 0; t < NT; ++t) {
            rem.insert(rem.end(), tile_def[t].begin(), tile_def[t].end());
            std::vector<TileEdge>().swap(tile_def[t]);
        }

        radix_sort_u32(rem, workers, [](const TileEdge& x) { return x.step; }, config.interrupt);

        std::vector<PairRec> stitch_pairs;
        stitch_pairs.reserve(rem.size());
        uint8_t basis[2] = {0, 0};
        int classes = 0;
        for (size_t k = 0; k < rem.size(); ++k) {
            if (k % kInterruptEdges == 0) cubicalripser::check_interrupt(config.interrupt);
            const TileEdge& ie = rem[k];
            const uint32_t idx = static_cast<uint32_t>(M - 1u - ie.step);
            uint32_t u = ie.ru;
            uint32_t v = ie.rv;
            uint8_t ew = 0;
            if constexpr (Periodic) {
                if (use_torus_parity) {
                    ew = static_cast<uint8_t>(((u >> 31) & 1u) | (((v >> 31) & 1u) << 1));
                    u &= 0x7fffffffu;
                    v &= 0x7fffffffu;
                }
            }
            uint32_t r1, r2;
            uint8_t step_pty = 0;
            bool winding = false;
            if constexpr (Periodic) winding = torus && classes < 2;
            if (winding) {
                uint8_t pa = 0, pb = 0;
                r1 = uf_find_parity(s_parent, s_parity, u, pa);
                r2 = uf_find_parity(s_parent, s_parity, v, pb);
                step_pty = static_cast<uint8_t>(pa ^ pb ^ ew);
            } else {
                r1 = uf_find(s_parent, u);
                r2 = uf_find(s_parent, v);
            }
            if (r1 == r2) {
                if (winding && add_to_basis(basis, 2, step_pty)) {
                    ++classes;
                    if (ed[idx].t < threshold) {
                        stitch_pairs.push_back({ie.step, INVALID_ID});
                    }
                }
                continue;
            }
            const double rb1 = square_root_birth(r1);
            const double rb2 = square_root_birth(r2);
            uint32_t younger, older;
            if (rb1 < rb2) { younger = r1; older = r2; }
            else if (rb1 > rb2) { younger = r2; older = r1; }
            else { younger = (r1 < r2) ? r1 : r2; older = (younger == r1) ? r2 : r1; }
            const double bp = ed[idx].t;
            const double dp = (younger == r1) ? rb1 : rb2;
            if (bp != dp) {
                if (dp < threshold) {
                    stitch_pairs.push_back({ie.step, younger});
                } else if (Periodic && younger >= outside_id) {
                    if (bp < threshold) stitch_pairs.push_back({ie.step, younger});
                } else {
                    stitch_pairs.push_back({ie.step, younger});
                }
            }
            if (winding) s_parity[younger] = step_pty;
            s_parent[younger] = older;
        }
        std::vector<TileEdge>().swap(rem);
        std::vector<uint32_t>().swap(s_parent);
        std::vector<uint8_t>().swap(s_parity);

        size_t total_pairs = stitch_pairs.size();
        for (uint32_t t = 0; t < NT; ++t) total_pairs += tile_pairs[t].size();
        std::vector<PairRec> all_p(total_pairs);
        size_t off = 0;
        std::copy(stitch_pairs.begin(), stitch_pairs.end(), all_p.begin() + off);
        off += stitch_pairs.size();
        std::vector<PairRec>().swap(stitch_pairs);
        for (uint32_t t = 0; t < NT; ++t) {
            std::copy(tile_pairs[t].begin(), tile_pairs[t].end(), all_p.begin() + off);
            off += tile_pairs[t].size();
            std::vector<PairRec>().swap(tile_pairs[t]);
        }
        radix_sort_u32(all_p, workers, [](const PairRec& p) { return p.step; }, config.interrupt);
        return all_p;
    };

    auto emit_all_pairs = [&](const TileLayout& h0_tiles,
                              H0DeferredResult& h0_res,
                              std::vector<PairRec>& h1_recs,
                              const std::vector<WritePairs>& h2_pairs) {
        const size_t n_h0_fin = h0_res.finite.size();
        const size_t n_h0_ess = h0_res.essential.size();
        const size_t n_h1 = h1_recs.size();
        const size_t n_h2 = h2_pairs.size();
        const size_t total_add = n_h0_fin + n_h0_ess + n_h1 + n_h2;
        if (total_add == 0) {
            release_work();
            return;
        }
        const size_t base = writepairs.size();
        // Exact single allocation avoids vector capacity doubling.
        writepairs.reserve(base + total_add);
        writepairs.resize(base + n_h0_fin + n_h0_ess + n_h1);
        const SortKey* const ed = edges.data();
        const size_t M = edges.size();

        WritePairs* const dst_h0 = writepairs.data() + base;
        cubicalripser::parallel_blocks(
            n_h0_fin, workers,
            [&](unsigned, size_t b, size_t e) {
                for (size_t k = b; k < e; ++k) {
                    if ((k - b) % kInterruptEdges == 0) cubicalripser::check_interrupt(config.interrupt);
                    const uint32_t idx = h0_res.finite[k].step;
                    const uint32_t younger = h0_res.finite[k].younger;
                    uint32_t vy, vx;
                    h0_tiles.div_gw.divmod(younger, vy, vx);
                    const double birth = tcon ? g.t_vertex_birth(vx, vy) : pix_data[younger];
                    const double death = ed[idx].t;
                    uint32_t bx, by, dx, dy;
                    vertex_parent_pixel(vx, vy, birth, bx, by);
                    creator_pixel(ed[idx].coord, dx, dy);
                    dst_h0[k] = WritePairs(0, birth, death, bx, by, 0u, 0u, dx, dy, 0u, 0u);
                }
            },
            config.interrupt);
        std::vector<PairRec>().swap(h0_res.finite);

        WritePairs* const dst_ess = dst_h0 + n_h0_fin;
        for (size_t k = 0; k < n_h0_ess; ++k) {
            if (k % kInterruptEdges == 0) cubicalripser::check_interrupt(config.interrupt);
            const uint32_t r = h0_res.essential[k];
            uint32_t vy, vx;
            h0_tiles.div_gw.divmod(r, vy, vx);
            const double birth = tcon ? g.t_vertex_birth(vx, vy) : pix_data[r];
            uint32_t bx, by;
            vertex_parent_pixel(vx, vy, birth, bx, by);
            dst_ess[k] = WritePairs(0, birth, threshold, bx, by, 0u, 0u,
                                    NO_VOXEL, NO_VOXEL, NO_VOXEL, NO_VOXEL);
        }
        std::vector<uint32_t>().swap(h0_res.essential);

        if (n_h1 > 0) {
            WritePairs* const dst_h1 = dst_ess + n_h0_ess;
            cubicalripser::parallel_blocks(
                n_h1, workers,
                [&](unsigned, size_t b, size_t e) {
                    for (size_t k = b; k < e; ++k) {
                        if ((k - b) % kInterruptEdges == 0) cubicalripser::check_interrupt(config.interrupt);
                        const uint32_t idx = static_cast<uint32_t>(M - 1u - h1_recs[k].step);
                        const uint32_t younger = h1_recs[k].younger;
                        const SortKey& ek = ed[idx];
                        uint32_t cx, cy;
                        creator_pixel(ek.coord, cx, cy);
                        if (younger == INVALID_ID || (Periodic && younger >= outside_id)) {
                            dst_h1[k] = WritePairs(1, ek.t, threshold, cx, cy, 0u, 0u,
                                                   NO_VOXEL, NO_VOXEL, NO_VOXEL, NO_VOXEL);
                        } else {
                            const double dp = g.square_birth(younger);
                            if (dp < threshold) {
                                uint32_t dx, dy;
                                square_pixel(younger, dx, dy);
                                dst_h1[k] = WritePairs(1, ek.t, dp, cx, cy, 0u, 0u, dx, dy, 0u, 0u);
                            } else {
                                dst_h1[k] = WritePairs(1, ek.t, dp, cx, cy, 0u, 0u,
                                                       NO_VOXEL, NO_VOXEL, NO_VOXEL, NO_VOXEL);
                            }
                        }
                    }
                },
                config.interrupt);
            std::vector<PairRec>().swap(h1_recs);
        }

        release_work();
        writepairs.insert(writepairs.end(), h2_pairs.begin(), h2_pairs.end());
    };

    const TileLayout h0_tiles(VH, VW);
    const size_t h0_end = all_critical
        ? 0u
        : static_cast<size_t>(
              std::lower_bound(edges.begin(), edges.end(), threshold,
                               [](const SortKey& e, double thr) { return e.t < thr; }) -
              edges.begin());

    // The tiled sweeps are faster where the plain ones, one thread for each
    // dimension, wait for memory: with many edges, many components to join
    // and an order that jumps about the image.  Edges of equal birth come in
    // the order of the scan, so with few births the plain sweeps are faster;
    // 64 edges, spread over the order, tell.  The limits are measured.
    auto tiled_sweeps_pay = [&](unsigned min_workers, size_t min_edges,
                                size_t critical_cells, size_t total_cells) {
        if (workers < min_workers || total_cells == 0 || h0_end < min_edges ||
            critical_cells < total_cells / 32u) {
            return false;
        }
        const size_t step = h0_end / 64u;
        int births = 1;
        for (size_t i = step; i < 64u * step; i += step) births += edges[i].t != edges[i - step].t;
        return births >= 16;
    };

    if (!want_h1) {
        if (h0_tiles.nt >= 2u && tiled_sweeps_pay(2u, size_t{1} << 18, critical_vertices, nvert)) {
            init_parallel_scratch();
            auto h0_res = run_h0_parallel(h0_end, h0_tiles);
            release_parallel_scratch();
            std::vector<PairRec> empty_h1;
            std::vector<WritePairs> empty_h2;
            emit_all_pairs(h0_tiles, h0_res, empty_h1, empty_h2);
        } else {
            auto h0_pairs = compute_h0_pairs();
            release_work();
            if (writepairs.empty()) writepairs.swap(h0_pairs);
            else append(h0_pairs);
        }
        return;
    }

    if (!want_h0) {
        const TileLayout h1_tiles(IH, SW);
        if (h1_tiles.nt >= 2u && nvert > 0 && critical_vertices >= nvert / 32u &&
            tiled_sweeps_pay(2u, size_t{1} << 18, critical_squares, nsq)) {
            init_parallel_scratch();
            auto h1_recs = run_h1_parallel(h1_tiles);
            H0DeferredResult empty_h0;
            std::vector<WritePairs> empty_h2;
            emit_all_pairs(h0_tiles, empty_h0, h1_recs, empty_h2);
        } else {
            auto h1_pairs = compute_h1_pairs();
            release_work();
            if (writepairs.empty()) writepairs.swap(h1_pairs);
            else append(h1_pairs);
        }
        return;
    }

    std::vector<WritePairs> h2_pairs;
    if constexpr (Periodic) {
        if (torus && config.maxdim >= 2) {
            // The class of the 2-torus, born when its last square enters:
            // the last in the order of the general algorithm, of largest
            // birth and then smallest index.
            // On the torus the squares are numbered 0, ..., nsq - 1.
            size_t last = 0;
            double last_birth = g.square_birth(0);
            if (workers <= 1 || nsq < 4096) {
                for (size_t i = 1; i < nsq; ++i) {
                    const double b = g.square_birth(static_cast<uint32_t>(i));
                    if (b > last_birth) { last = i; last_birth = b; }
                }
            } else {
                std::vector<size_t> best_i(workers, 0);
                std::vector<double> best_b(workers, last_birth);
                cubicalripser::parallel_blocks(
                    nsq, workers,
                    [&](unsigned w, size_t b, size_t e) {
                        size_t li = b;
                        double lb = g.square_birth(static_cast<uint32_t>(b));
                        for (size_t i = b + 1; i < e; ++i) {
                            if ((i - b) % kInterruptEdges == 0) {
                                cubicalripser::check_interrupt(config.interrupt);
                            }
                            const double v = g.square_birth(static_cast<uint32_t>(i));
                            if (v > lb) { li = i; lb = v; }
                        }
                        best_i[w] = li;
                        best_b[w] = lb;
                    },
                    config.interrupt);
                for (unsigned w = 0; w < workers; ++w) {
                    if (best_b[w] > last_birth ||
                        (best_b[w] == last_birth && best_i[w] < last)) {
                        last = best_i[w];
                        last_birth = best_b[w];
                    }
                }
            }
            if (last_birth < threshold) {
                uint32_t bx, by;
                square_pixel(last, bx, by);
                h2_pairs.emplace_back(2, last_birth, threshold,
                                      bx, by, 0u, 0u,
                                      NO_VOXEL, NO_VOXEL, NO_VOXEL, NO_VOXEL);
            }
        }
    }

    const TileLayout h1_tiles(IH, SW);
    if (h0_tiles.nt >= 2u && h1_tiles.nt >= 2u &&
        tiled_sweeps_pay(4u, size_t{1} << 20, critical_vertices, nvert)) {
        init_parallel_scratch();
        auto h0_res = run_h0_parallel(h0_end, h0_tiles);
        auto h1_recs = run_h1_parallel(h1_tiles);
        emit_all_pairs(h0_tiles, h0_res, h1_recs, h2_pairs);
        return;
    }

    std::vector<WritePairs> h0_pairs;
    std::vector<WritePairs> h1_pairs;
    // H0 here and H1 on a second thread.  If that thread cannot be started,
    // H1 runs here after H0; an exception in either is rethrown here.
    cubicalripser::parallel_blocks(2, 2, [&](unsigned, size_t begin, size_t) {
        if (begin == 0) h0_pairs = compute_h0_pairs();
        else h1_pairs = compute_h1_pairs();
    }, config.interrupt);
    release_work();
    writepairs.reserve(writepairs.size() + h0_pairs.size() + h1_pairs.size() + h2_pairs.size());
    append(h0_pairs);
    append(h1_pairs);
    append(h2_pairs);
}

} // namespace

void compute_PH_2d(DenseCubicalGrids* dcg,
                   std::vector<WritePairs>& writepairs,
                   const Config& config,
                   bool h1_only) {
    if (config.periodic == 0) {
        compute_PH_2d_impl<false>(dcg, writepairs, config, h1_only);
    } else {
        compute_PH_2d_impl<true>(dcg, writepairs, config, h1_only);
    }
}
