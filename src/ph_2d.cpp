/* ph_2d.cpp -- specialized 2-D persistent homology computation
 *   H_1 is computed by Alexander duality on S^2 -- union-find on the 2-cells plus
 *            one virtual "outside" component, sweeping edges by descending
 *            birth. This avoids the priority-queue-based column reduction
 *            entirely.
 *
 * Implementation notes:
 *   - We sort a compact 16-byte (t, edge_index) key array once and iterate
 *     forward for H_0 and backward for H_1, so the sort cost is paid only
 *     once.
 *   - Edge records do not store the "creator pixel" coordinates; they are
 *     recomputed at emit time (the emit path is short relative to the
 *     reduction).
 */

#include "ph_2d.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "config.h"
#include "cube.h"
#include "dense_cubical_grids.h"
#include "parallel.h"
#include "union_find.h"
#include "write_pairs.h"

namespace {

constexpr uint32_t INVALID_ID = std::numeric_limits<uint32_t>::max();

struct PlanarDenseView {
    const double* data{nullptr};
    uint32_t width{0};
    uint32_t height{0};

    double operator()(uint32_t x, uint32_t y) const {
        return data[static_cast<size_t>(x) + static_cast<size_t>(width) * y];
    }
};

// Compact 24-byte edge record. v1/v2 are vertex endpoints (for H_0);
// s1/s2 are adjacent square ids (or INVALID_ID for outside; for H_1).
struct EdgeRec {
    double t;
    uint32_t v1;
    uint32_t v2;
    uint32_t s1;
    uint32_t s2;
};

// 16-byte (t, idx) sort key. We sort this array instead of the edge
// records to keep the sort working set small (~32 MB for 2 M edges
// rather than ~64 MB).
struct SortKey {
    double t;
    uint32_t idx;
    uint32_t pad;  // alignment / cache-line friendly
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

void counting_sort_by_t(std::vector<SortKey>& keys, uint32_t max_value,
                        unsigned workers) {
    const size_t N = keys.size();
    if (N <= 1) return;

    const unsigned bucket_count = max_value + 1u;
    std::vector<SortKey> tmp(N);
    const SortKey* src = keys.data();
    SortKey* dst = tmp.data();

    if (workers <= 1) {
        std::vector<uint32_t> counts(bucket_count, 0u);
        for (size_t i = 0; i < N; ++i) {
            uint32_t bucket = 0;
            const bool ok = try_uint_bucket(src[i].t, max_value, bucket);
            (void)ok;
            counts[bucket]++;
        }
        uint32_t sum = 0;
        for (unsigned i = 0; i < bucket_count; ++i) {
            const uint32_t c = counts[i];
            counts[i] = sum;
            sum += c;
        }
        for (size_t i = 0; i < N; ++i) {
            uint32_t bucket = 0;
            const bool ok = try_uint_bucket(src[i].t, max_value, bucket);
            (void)ok;
            dst[counts[bucket]++] = src[i];
        }
        keys.swap(tmp);
        return;
    }

    std::vector<uint32_t> histogram;
    cubicalripser::radix_pass(
        N, bucket_count, workers, histogram,
        [src, max_value](size_t i) {
            uint32_t bucket = 0;
            const bool ok = try_uint_bucket(src[i].t, max_value, bucket);
            (void)ok;
            return bucket;
        },
        [src, dst](size_t i, uint32_t pos) { dst[pos] = src[i]; });

    keys.swap(tmp);
}

// LSD radix sort of `keys` ascending by `.t`. Stable for ties (preserves
// input order).
//
// Six passes of 11-bit digits cover 66 bits (more than the 64 needed) and
// keep each per-pass histogram small enough (8 KiB) to live in L1.
void radix_sort_by_t(std::vector<SortKey>& keys, unsigned workers) {
    const size_t N = keys.size();
    if (N <= 1) return;

    constexpr int RADIX_BITS = 11;
    constexpr int N_PASSES = 6;  // even, so output ends back in `keys`
    constexpr unsigned BUCKETS = 1u << RADIX_BITS;
    constexpr uint64_t MASK = BUCKETS - 1;

    std::vector<SortKey> tmp(N);
    SortKey* a = keys.data();
    SortKey* b = tmp.data();

    // Precompute radix keys; carry them along during the passes so we don't
    // recompute the bit-twiddle on every pass.
    std::vector<uint64_t> rk_a(N), rk_b(N);
    uint64_t* ka = rk_a.data();
    uint64_t* kb = rk_b.data();
    cubicalripser::parallel_blocks(
        N, workers, [&](unsigned, size_t begin, size_t end) {
            for (size_t i = begin; i < end; ++i) ka[i] = double_to_radix(a[i].t);
        });

    if (workers <= 1) {
        // Kept verbatim: routing the single-threaded case through the generic
        // radix_pass helper measured 1.10x slower on 2048^2/4096^2 (the helper
        // reads the radix key twice per element, once for the digit and once
        // for the copy).  The default must not pay for the threaded path.
        uint32_t hist[BUCKETS];
        for (int pass = 0; pass < N_PASSES; ++pass) {
            const int shift = pass * RADIX_BITS;
            std::memset(hist, 0, sizeof(hist));
            for (size_t i = 0; i < N; ++i) ++hist[(ka[i] >> shift) & MASK];
            uint32_t sum = 0;
            for (unsigned i = 0; i < BUCKETS; ++i) {
                uint32_t c = hist[i];
                hist[i] = sum;
                sum += c;
            }
            for (size_t i = 0; i < N; ++i) {
                const uint64_t bk = (ka[i] >> shift) & MASK;
                const uint32_t pos = hist[bk]++;
                b[pos] = a[i];
                kb[pos] = ka[i];
            }
            std::swap(a, b);
            std::swap(ka, kb);
        }
    } else {
        std::vector<uint32_t> histogram;
        for (int pass = 0; pass < N_PASSES; ++pass) {
            const int shift = pass * RADIX_BITS;
            // Capture the buffer pointers by value; a by-reference capture makes
            // the compiler reload them from the stack on every element.
            const SortKey* src = a;
            SortKey* dst = b;
            const uint64_t* ksrc = ka;
            uint64_t* kdst = kb;
            cubicalripser::radix_pass(
                N, BUCKETS, workers, histogram,
                [ksrc, shift, MASK](size_t i) {
                    return static_cast<unsigned>((ksrc[i] >> shift) & MASK);
                },
                [src, dst, ksrc, kdst](size_t i, uint32_t pos) {
                    dst[pos] = src[i];
                    kdst[pos] = ksrc[i];
                });
            std::swap(a, b);
            std::swap(ka, kb);
        }
    }
    // Even number of passes => sorted output is in `keys.data()` already.
    if (a != keys.data()) {
        std::memcpy(keys.data(), a, N * sizeof(SortKey));
    }
}

void sort_keys_by_t(std::vector<SortKey>& keys, unsigned workers) {
    if (keys.size() <= 1) return;

    uint32_t counting_limit = 0u;
    if (detect_counting_sort_limit(keys, counting_limit)) {
        counting_sort_by_t(keys, counting_limit, workers);
        return;
    }
    radix_sort_by_t(keys, workers);
}

} // namespace

bool compute_PH_2d(DenseCubicalGrids* dcg,
                   std::vector<WritePairs>& writepairs,
                   const Config& config) {
    if (dcg->dim == 0 || dcg->dim >= 3) return false;
    if (dcg->az != 1 || dcg->aw != 1) return false;
    if (config.method != LINKFIND) return false;
    if (config.periodic != 0) return false; // the planar H_1 needs a boundary

    const bool one_dim = (dcg->dim == 1);
    const bool tcon = config.tconstruction;
    const double threshold = dcg->threshold;
    const bool print = config.print;

    const uint32_t IH = tcon ? (dcg->ax - 1u) : dcg->ax;
    const uint32_t IW = one_dim ? 1u : (tcon ? (dcg->ay - 1u) : dcg->ay);
    if (IH == 0 || IW == 0) return false;

    const uint32_t VH = tcon ? (IH + 1u) : IH;
    const uint32_t VW = one_dim ? 1u : (tcon ? (IW + 1u) : IW);
    const uint32_t SH = one_dim ? 0u : (tcon ? IH : (IH > 0 ? IH - 1u : 0u));
    const uint32_t SW = one_dim ? 0u : (tcon ? IW : (IW > 0 ? IW - 1u : 0u));

    // One worker count for the whole routine, sized from the pixel count.  All
    // threaded phases below are index-disjoint writes or a stable sort whose
    // partitioning does not depend on the worker count, so the emitted pairs
    // are identical for any value (1 keeps the original sequential code paths).
    const unsigned workers = cubicalripser::worker_count(
        config.num_threads, static_cast<size_t>(IH) * IW, size_t{1} << 16);

    std::vector<double> pix_storage;
    PlanarDenseView pix;
    if (!dcg->planar_fastpath_dense.empty()) {
        pix = {dcg->planar_fastpath_dense.data(), IH, IW};
    } else {
        pix_storage.resize(static_cast<size_t>(IH) * IW);
        const auto& dense = *dcg->dense;
        for (uint32_t y = 0; y < IW; ++y) {
            for (uint32_t x = 0; x < IH; ++x) {
                pix_storage[static_cast<size_t>(x) + static_cast<size_t>(IH) * y] =
                    dense(x + 1, y + 1, 1);
            }
        }
        pix = {pix_storage.data(), IH, IW};
    }
    auto pix_at = [&](uint32_t x, uint32_t y) -> double {
        return pix(x, y);
    };
    auto sq_lin = [&](uint32_t sx, uint32_t sy) -> uint32_t {
        return static_cast<uint32_t>(static_cast<size_t>(sx) +
                                     static_cast<size_t>(SH) * sy);
    };
    auto vx_lin = [&](uint32_t x, uint32_t y) -> uint32_t {
        return static_cast<uint32_t>(static_cast<size_t>(x) +
                                     static_cast<size_t>(VH) * y);
    };

    const size_t nvert = static_cast<size_t>(VH) * VW;
    std::vector<double> v_birth(nvert);
    if (one_dim) {
        for (uint32_t vx = 0; vx < VH; ++vx) {
            double m = threshold;
            if (tcon) {
                if (vx > 0) m = std::min(m, pix_at(vx - 1, 0));
                if (vx < IH) m = std::min(m, pix_at(vx, 0));
            } else {
                m = pix_at(vx, 0);
            }
            v_birth[vx_lin(vx, 0)] = m;
        }
    } else if (tcon) {
        for (uint32_t vy = 0; vy < VW; ++vy) {
            for (uint32_t vx = 0; vx < VH; ++vx) {
                double m = threshold;
                if (vx > 0 && vy > 0) m = std::min(m, pix_at(vx - 1, vy - 1));
                if (vx < IH && vy > 0) m = std::min(m, pix_at(vx, vy - 1));
                if (vx > 0 && vy < IW) m = std::min(m, pix_at(vx - 1, vy));
                if (vx < IH && vy < IW) m = std::min(m, pix_at(vx, vy));
                v_birth[vx_lin(vx, vy)] = m;
            }
        }
    } else {
        for (uint32_t vy = 0; vy < VW; ++vy) {
            for (uint32_t vx = 0; vx < VH; ++vx) {
                v_birth[vx_lin(vx, vy)] = pix_at(vx, vy);
            }
        }
    }

    const size_t nsq = static_cast<size_t>(SH) * SW;
    std::vector<double> sq_birth(nsq);
    std::vector<uint32_t> sq_maxx;
    std::vector<uint32_t> sq_maxy;
    if (!one_dim && tcon) {
        for (uint32_t sy = 0; sy < SW; ++sy) {
            for (uint32_t sx = 0; sx < SH; ++sx) {
                sq_birth[sq_lin(sx, sy)] = pix_at(sx, sy);
            }
        }
    } else if (!one_dim) {
        sq_maxx.assign(nsq, 0u);
        sq_maxy.assign(nsq, 0u);
        for (uint32_t sy = 0; sy < SW; ++sy) {
            for (uint32_t sx = 0; sx < SH; ++sx) {
                const double p00 = pix_at(sx, sy);
                const double p10 = pix_at(sx + 1, sy);
                const double p11 = pix_at(sx + 1, sy + 1);
                const double p01 = pix_at(sx, sy + 1);
                double mv = p00;
                uint32_t mx = sx;
                uint32_t my = sy;
                if (p10 > mv) { mv = p10; mx = sx + 1; my = sy; }
                if (p11 > mv) { mv = p11; mx = sx + 1; my = sy + 1; }
                if (p01 > mv) { mv = p01; mx = sx; my = sy + 1; }
                const uint32_t lin = sq_lin(sx, sy);
                sq_birth[lin] = mv;
                sq_maxx[lin] = mx;
                sq_maxy[lin] = my;
            }
        }
    }

    const uint32_t EX_RANGE_X = one_dim ? (tcon ? IH : (IH > 0 ? IH - 1u : 0u)) : SH;
    const uint32_t EX_RANGE_Y = one_dim ? 1u : (tcon ? VW : IW);
    const uint32_t EY_RANGE_X = one_dim ? 0u : (tcon ? VH : IH);
    const uint32_t EY_RANGE_Y = one_dim ? 0u : SW;

    const size_t cap = one_dim
        ? static_cast<size_t>(EX_RANGE_X)
        : static_cast<size_t>(EX_RANGE_X) * EX_RANGE_Y +
              static_cast<size_t>(EY_RANGE_X) * EY_RANGE_Y;
    std::vector<EdgeRec> edges;
    edges.reserve(cap);
    std::vector<uint64_t> ecoord;
    ecoord.reserve(cap);
    // Edges at the threshold never enter: H_0 stops before them and they give
    // H_1 no pair, but the dual union-find over the squares joins along them
    // first.  They stay out of the sort and are appended after it.  The sort is
    // stable and would have put them last in this same order, so the sequence
    // is unchanged and only the edges below the threshold are sorted.  Without
    // a threshold the edges are not split: the test per edge measured about 1%
    // slower on 2048^2 input.
    std::vector<EdgeRec> edges_at_threshold;
    std::vector<uint64_t> ecoord_at_threshold;
    auto push_edge = [&](const EdgeRec& e, uint64_t coord, auto split) {
        if (decltype(split)::value && e.t >= threshold) {
            edges_at_threshold.push_back(e);
            ecoord_at_threshold.push_back(coord);
        } else {
            edges.push_back(e);
            ecoord.push_back(coord);
        }
    };

    auto pack_edge_coord = [](uint32_t etype, uint32_t ex, uint32_t ey) -> uint64_t {
        return (static_cast<uint64_t>(etype) << 62) |
               (static_cast<uint64_t>(ex) << 31) |
               static_cast<uint64_t>(ey);
    };

    auto unpack_edge_coord = [](uint64_t packed, uint32_t& etype, uint32_t& ex, uint32_t& ey) {
        etype = static_cast<uint32_t>(packed >> 62);
        ex = static_cast<uint32_t>((packed >> 31) & 0x7fffffffu);
        ey = static_cast<uint32_t>(packed & 0x7fffffffu);
    };

    auto add_xedge = [&](uint32_t ex, uint32_t ey, auto split) {
        if (one_dim) {
            const double t = tcon ? pix_at(ex, 0) : std::max(pix_at(ex, 0), pix_at(ex + 1, 0));
            if (t >= threshold) return;
            edges.push_back({t, vx_lin(ex, 0), vx_lin(ex + 1, 0), INVALID_ID, INVALID_ID});
            ecoord.push_back(pack_edge_coord(0u, ex, 0u));
            return;
        }
        // In a V-construction image one pixel high or wide, an edge has no
        // square on either side.  It still joins two vertices (H_0); with the
        // outside on both sides it gives no H_1 pair.
        const bool has_above = (ey >= 1);
        const bool has_below = (ey < SW);
        uint32_t s_a = INVALID_ID, s_b = INVALID_ID;
        double pa = threshold, pb = threshold;
        if (has_above) {
            s_a = sq_lin(ex, ey - 1);
            pa = tcon ? pix_at(ex, ey - 1) : sq_birth[s_a];
        }
        if (has_below) {
            s_b = sq_lin(ex, ey);
            pb = tcon ? pix_at(ex, ey) : sq_birth[s_b];
        }
        double t;
        if (tcon) {
            t = std::min(pa, pb);
        } else {
            const double e0 = pix_at(ex, ey);
            const double e1 = pix_at(ex + 1, ey);
            t = std::max(e0, e1);
        }
        push_edge({t, vx_lin(ex, ey), vx_lin(ex + 1, ey), s_a, s_b},
                  pack_edge_coord(0u, ex, ey), split);
    };

    auto add_yedge = [&](uint32_t ex, uint32_t ey, auto split) {
        const bool has_left = (ex >= 1);
        const bool has_right = (ex < SH);
        uint32_t s_l = INVALID_ID, s_r = INVALID_ID;
        double pl = threshold, pr = threshold;
        if (has_left) {
            s_l = sq_lin(ex - 1, ey);
            pl = tcon ? pix_at(ex - 1, ey) : sq_birth[s_l];
        }
        if (has_right) {
            s_r = sq_lin(ex, ey);
            pr = tcon ? pix_at(ex, ey) : sq_birth[s_r];
        }
        double t;
        if (tcon) {
            t = std::min(pl, pr);
        } else {
            const double e0 = pix_at(ex, ey);
            const double e1 = pix_at(ex, ey + 1);
            t = std::max(e0, e1);
        }
        push_edge({t, vx_lin(ex, ey), vx_lin(ex, ey + 1), s_l, s_r},
                  pack_edge_coord(1u, ex, ey), split);
    };

    auto add_edges = [&](auto split) {
        for (uint32_t ey = 0; ey < EX_RANGE_Y; ++ey) {
            for (uint32_t ex = 0; ex < EX_RANGE_X; ++ex) {
                add_xedge(ex, ey, split);
            }
        }
        for (uint32_t ey = 0; ey < EY_RANGE_Y; ++ey) {
            for (uint32_t ex = 0; ex < EY_RANGE_X; ++ex) {
                add_yedge(ex, ey, split);
            }
        }
    };
    if (threshold < DBL_MAX) {
        add_edges(std::true_type{});
    } else {
        add_edges(std::false_type{});
    }

    auto creator_pixel = [&](uint32_t i, uint32_t& cx, uint32_t& cy) {
        uint32_t etype, ex, ey;
        unpack_edge_coord(ecoord[i], etype, ex, ey);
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
                const bool has_above = (ey >= 1);
                const bool has_below = (ey < SW);
                if (has_below && has_above) {
                    const double pb = pix_at(ex, ey);
                    const double pa = pix_at(ex, ey - 1);
                    if (pb <= pa) { cx = ex; cy = ey; } else { cx = ex; cy = ey - 1; }
                } else if (has_below) {
                    cx = ex; cy = ey;
                } else {
                    cx = ex; cy = ey - 1;
                }
            } else {
                const double e0 = pix_at(ex, ey);
                const double e1 = pix_at(ex + 1, ey);
                if (e0 >= e1) { cx = ex; cy = ey; } else { cx = ex + 1; cy = ey; }
            }
        } else {
            if (tcon) {
                const bool has_left = (ex >= 1);
                const bool has_right = (ex < SH);
                if (has_left && has_right) {
                    const double pr = pix_at(ex, ey);
                    const double pl = pix_at(ex - 1, ey);
                    if (pr <= pl) { cx = ex; cy = ey; } else { cx = ex - 1; cy = ey; }
                } else if (has_right) {
                    cx = ex; cy = ey;
                } else {
                    cx = ex - 1; cy = ey;
                }
            } else {
                const double e0 = pix_at(ex, ey);
                const double e1 = pix_at(ex, ey + 1);
                if (e0 >= e1) { cx = ex; cy = ey; } else { cx = ex; cy = ey + 1; }
            }
        }
    };

    // Raw pointers captured by value, not the vectors by reference: a
    // by-reference capture stops the compiler keeping the base addresses in
    // registers across the loop.
    std::vector<SortKey> keys(edges.size());
    {
        SortKey* key_out = keys.data();
        const EdgeRec* edge_in = edges.data();
        cubicalripser::parallel_blocks(
            edges.size(), workers,
            [key_out, edge_in](unsigned, size_t begin, size_t end) {
                for (size_t i = begin; i < end; ++i) {
                    key_out[i].t = edge_in[i].t;
                    key_out[i].idx = static_cast<uint32_t>(i);
                }
            });
    }
    sort_keys_by_t(keys, workers);
    {
        // With room for the edges at the threshold, added below.
        const size_t total = edges.size() + edges_at_threshold.size();
        std::vector<EdgeRec> sorted_edges;
        sorted_edges.reserve(total);
        sorted_edges.resize(edges.size());
        std::vector<uint64_t> sorted_coords;
        sorted_coords.reserve(total);
        sorted_coords.resize(edges.size());
        EdgeRec* edge_out = sorted_edges.data();
        uint64_t* coord_out = sorted_coords.data();
        const EdgeRec* edge_in = edges.data();
        const uint64_t* coord_in = ecoord.data();
        const SortKey* key_in = keys.data();
        cubicalripser::parallel_blocks(
            edges.size(), workers,
            [edge_out, coord_out, edge_in, coord_in, key_in](
                unsigned, size_t begin, size_t end) {
                for (size_t i = begin; i < end; ++i) {
                    edge_out[i] = edge_in[key_in[i].idx];
                    coord_out[i] = coord_in[key_in[i].idx];
                }
            });
        edges.swap(sorted_edges);
        ecoord.swap(sorted_coords);
    }
    // Edges with a positive NaN birth (NaN input) sort after those at the
    // threshold; keep them last.
    size_t at = edges.size();
    while (at > 0 && std::isnan(edges[at - 1].t) && !std::signbit(edges[at - 1].t)) --at;
    edges.insert(edges.begin() + static_cast<std::ptrdiff_t>(at),
                 edges_at_threshold.begin(), edges_at_threshold.end());
    ecoord.insert(ecoord.begin() + static_cast<std::ptrdiff_t>(at),
                  ecoord_at_threshold.begin(), ecoord_at_threshold.end());
    std::vector<EdgeRec>().swap(edges_at_threshold);
    std::vector<uint64_t>().swap(ecoord_at_threshold);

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
        if (vx < IH && vy < IW && pix_at(vx, vy) == b) { bx = vx; by = vy; return; }
        if (vx > 0 && vy < IW && pix_at(vx - 1, vy) == b) { bx = vx - 1; by = vy; return; }
        if (vx > 0 && vy > 0 && pix_at(vx - 1, vy - 1) == b) { bx = vx - 1; by = vy - 1; return; }
        if (vx < IH && vy > 0 && pix_at(vx, vy - 1) == b) { bx = vx; by = vy - 1; return; }
        bx = (vx == 0) ? 0u : vx - 1u;
        by = (vy == 0) ? 0u : vy - 1u;
    };

    auto compute_h0_pairs = [&]() {
        std::vector<WritePairs> pairs;
        std::vector<uint32_t> v_parent(nvert);
        std::iota(v_parent.begin(), v_parent.end(), 0u);
        std::vector<double> v_root_birth(nvert);
        std::vector<uint32_t> v_root_v(nvert);
        for (size_t i = 0; i < nvert; ++i) {
            v_root_birth[i] = v_birth[i];
            v_root_v[i] = static_cast<uint32_t>(i);
        }

        for (size_t i = 0; i < edges.size(); ++i) {
            const EdgeRec& e = edges[i];
            if (e.t >= threshold) break; // the rest never enter
            uint32_t r1 = uf_find(v_parent, e.v1);
            uint32_t r2 = uf_find(v_parent, e.v2);
            if (r1 == r2) continue;
            uint32_t younger;
            uint32_t older;
            if (v_root_birth[r1] > v_root_birth[r2]) { younger = r1; older = r2; }
            else if (v_root_birth[r1] < v_root_birth[r2]) { younger = r2; older = r1; }
            else { younger = (r1 > r2) ? r1 : r2; older = (younger == r1) ? r2 : r1; }
            const double b = v_root_birth[younger];
            const double d = e.t;
            if (b != d) {
                const uint32_t v_id = v_root_v[younger];
                const uint32_t vx = v_id % VH;
                const uint32_t vy = v_id / VH;
                uint32_t bx, by, dx, dy;
                vertex_parent_pixel(vx, vy, b, bx, by);
                creator_pixel(static_cast<uint32_t>(i), dx, dy);
                pairs.emplace_back(0, b, d,
                                   bx, by, 0u, 0u,
                                   dx, dy, 0u, 0u, print);
            }
            v_parent[younger] = older;
        }

        // The components left at the end never die; the threshold or values
        // at DBL_MAX can leave several.
        for (size_t i = 0; i < nvert; ++i) {
            if (v_parent[i] != static_cast<uint32_t>(i) || !(v_root_birth[i] < threshold)) {
                continue;
            }
            const uint32_t vx = v_root_v[i] % VH;
            const uint32_t vy = v_root_v[i] / VH;
            uint32_t bx, by;
            vertex_parent_pixel(vx, vy, v_root_birth[i], bx, by);
            pairs.emplace_back(0, v_root_birth[i], threshold,
                               bx, by, 0u, 0u,
                               NO_VOXEL, NO_VOXEL, NO_VOXEL, NO_VOXEL, print);
        }
        return pairs;
    };

    if (one_dim || config.maxdim < 1) {
        auto h0_pairs = compute_h0_pairs();
        writepairs.insert(writepairs.end(), h0_pairs.begin(), h0_pairs.end());
        return true;
    }

    auto compute_h1_pairs = [&]() {
        std::vector<WritePairs> pairs;
        const uint32_t outside_id = static_cast<uint32_t>(nsq);
        std::vector<uint32_t> s_parent(nsq + 1);
        std::vector<double> s_max_pix(nsq + 1);
        std::vector<uint32_t> s_max_x(nsq + 1, 0u);
        std::vector<uint32_t> s_max_y(nsq + 1, 0u);
        std::iota(s_parent.begin(), s_parent.end(), 0u);
        for (size_t i = 0; i < nsq; ++i) {
            s_max_pix[i] = sq_birth[i];
            if (tcon) {
                s_max_x[i] = static_cast<uint32_t>(i % SH);
                s_max_y[i] = static_cast<uint32_t>(i / SH);
            } else {
                s_max_x[i] = sq_maxx[i];
                s_max_y[i] = sq_maxy[i];
            }
        }
        s_max_pix[outside_id] = std::numeric_limits<double>::infinity();

        for (size_t i = edges.size(); i-- > 0;) {
            const EdgeRec& e = edges[i];
            const uint32_t a = (e.s1 == INVALID_ID) ? outside_id : e.s1;
            const uint32_t b = (e.s2 == INVALID_ID) ? outside_id : e.s2;
            uint32_t r1 = uf_find(s_parent, a);
            uint32_t r2 = uf_find(s_parent, b);
            if (r1 == r2) continue;
            uint32_t younger;
            uint32_t older;
            if (s_max_pix[r1] < s_max_pix[r2]) { younger = r1; older = r2; }
            else if (s_max_pix[r1] > s_max_pix[r2]) { younger = r2; older = r1; }
            else { younger = (r1 < r2) ? r1 : r2; older = (younger == r1) ? r2 : r1; }
            const double bp = e.t;
            const double dp = s_max_pix[younger];
            if (bp != dp) {
                uint32_t cx, cy;
                creator_pixel(static_cast<uint32_t>(i), cx, cy);
                if (dp < threshold) {
                    pairs.emplace_back(1, bp, dp,
                                       cx, cy, 0u, 0u,
                                       s_max_x[younger], s_max_y[younger], 0u, 0u,
                                       print);
                } else {
                    // The hole is never filled below the threshold.
                    pairs.emplace_back(1, bp, dp,
                                       cx, cy, 0u, 0u,
                                       NO_VOXEL, NO_VOXEL, NO_VOXEL, NO_VOXEL,
                                       print);
                }
            }
            s_parent[younger] = older;
        }
        return pairs;
    };

    std::vector<WritePairs> h0_pairs;
    std::vector<WritePairs> h1_pairs;
    std::thread h0_thread([&]() { h0_pairs = compute_h0_pairs(); });
    std::thread h1_thread([&]() { h1_pairs = compute_h1_pairs(); });
    h0_thread.join();
    h1_thread.join();

    writepairs.insert(writepairs.end(), h0_pairs.begin(), h0_pairs.end());
    writepairs.insert(writepairs.end(), h1_pairs.begin(), h1_pairs.end());
    return true;
}
