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
#include <stdexcept>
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
// keep each per-pass histogram small enough (8 KiB) to live in L1.  The radix
// key is recomputed from `.t` where it is needed (three integer operations)
// rather than carried in arrays of its own: those cost 16 more bytes per
// edge, and their extra 2048 write streams made each scatter pass slower
// (measured on x86-64 with 4 KiB pages).
void radix_sort_by_t(std::vector<SortKey>& keys, unsigned workers) {
    const size_t N = keys.size();
    if (N <= 1) return;

    constexpr int RADIX_BITS = 11;
    constexpr int N_PASSES = 6;
    constexpr unsigned BUCKETS = 1u << RADIX_BITS;
    constexpr uint64_t MASK = BUCKETS - 1;

    std::vector<SortKey> tmp(N);
    SortKey* a = keys.data();
    SortKey* b = tmp.data();

    if (workers <= 1) {
        // Not routed through the generic radix_pass helper, which measured
        // 1.10x slower on 2048^2/4096^2 single-threaded.  All six histograms
        // are counted in one read, and a pass whose digit is the same for
        // every key would move nothing, so it is skipped.
        std::vector<uint32_t> hist(static_cast<size_t>(N_PASSES) * BUCKETS, 0u);
        uint32_t* const h = hist.data();
        for (size_t i = 0; i < N; ++i) {
            const uint64_t k = double_to_radix(a[i].t);
            for (int pass = 0; pass < N_PASSES; ++pass) {
                ++h[pass * BUCKETS + ((k >> (pass * RADIX_BITS)) & MASK)];
            }
        }
        for (int pass = 0; pass < N_PASSES; ++pass) {
            const int shift = pass * RADIX_BITS;
            uint32_t* const ph = h + pass * BUCKETS;
            if (ph[(double_to_radix(a[0].t) >> shift) & MASK] == N) continue;
            uint32_t sum = 0;
            for (unsigned i = 0; i < BUCKETS; ++i) {
                const uint32_t c = ph[i];
                ph[i] = sum;
                sum += c;
            }
            for (size_t i = 0; i < N; ++i) {
                const uint32_t pos = ph[(double_to_radix(a[i].t) >> shift) & MASK]++;
                b[pos] = a[i];
            }
            std::swap(a, b);
        }
    } else {
        std::vector<uint32_t> histogram;
        for (int pass = 0; pass < N_PASSES; ++pass) {
            const int shift = pass * RADIX_BITS;
            // Capture the buffer pointers by value; a by-reference capture makes
            // the compiler reload them from the stack on every element.
            const SortKey* src = a;
            SortKey* dst = b;
            cubicalripser::radix_pass(
                N, BUCKETS, workers, histogram,
                [src, shift, MASK](size_t i) {
                    return static_cast<unsigned>((double_to_radix(src[i].t) >> shift) & MASK);
                },
                [src, dst](size_t i, uint32_t pos) { dst[pos] = src[i]; });
            std::swap(a, b);
        }
    }
    if (a != keys.data()) keys.swap(tmp);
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
    bool small_int = true;   // every birth is an integer in [0, 65535]
    bool neg_zero = false;   // some birth is -0.0
    // Some pixel is NaN or above the threshold (gridFromArray clamps every
    // other value, the embedded frame included); the order is then not one
    // the apparent pairs can rely on.
    bool irregular = false;

    void merge(const ScanFlags& o) {
        small_int = small_int && o.small_int;
        neg_zero = neg_zero || o.neg_zero;
        irregular = irregular || o.irregular;
    }
};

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
                        const Config& config) {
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

    std::vector<double> pix_storage;
    const double* pix_data = nullptr;
    if (!dcg->planar_fastpath_dense.empty()) {
        pix_data = dcg->planar_fastpath_dense.data();
    } else {
        pix_storage.resize(static_cast<size_t>(IH) * IW);
        const auto& dense = *dcg->dense;
        for (uint32_t y = 0; y < IW; ++y) {
            for (uint32_t x = 0; x < IH; ++x) {
                pix_storage[static_cast<size_t>(x) + static_cast<size_t>(IH) * y] =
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
    const bool want_h1 = !one_dim && config.maxdim >= 1;

    // Components of the outside: one around a grid without periodic axes, one
    // on each side of a cylinder, none around the torus.  They follow the
    // squares in the numbering (outside_id, and outside_id + 1 on the far side
    // of a cylinder), with births above every value.
    const bool torus = px && py;
    const uint32_t n_outside = !Periodic ? 1u : (torus ? 0u : 2u);
    const size_t nsq = static_cast<size_t>(SH) * SW;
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
    std::vector<uint32_t> v_parent(nvert);
    std::vector<uint8_t> v_pair(nvert);
    std::vector<uint32_t> s_parent;
    std::vector<uint8_t> s_pair;
    // On the torus: the winding parity (bit 0 for x, bit 1 for y) of the
    // path from each square to its parent, kept until both classes that
    // never die are found (see compute_h1_pairs).
    std::vector<uint8_t> s_parity;
    if (want_h1) {
        s_parent.resize(sq_ids + n_outside);
        s_pair.resize(sq_ids);
        for (uint32_t k = 0; k < n_outside; ++k) s_parent[sq_ids + k] = outside_id + k;
        if constexpr (Periodic) {
            if (torus) s_parity.resize(sq_ids);
        }
    }

    // `zero_distinct` orders -0.0 before +0.0 (radix sort) or not (counting
    // sort).  Returns the flags of the edge births the sort sees, each
    // edge counted once, at the vertex it leaves.
    auto find_apparent_pairs = [&](auto zero_distinct) -> ScanFlags {
        const double thr = threshold;
        auto edge_key = [thr, zero_distinct](double t) -> uint64_t {
            if (t >= thr) return std::numeric_limits<uint64_t>::max();
            uint64_t u;
            std::memcpy(&u, &t, sizeof(u));
            if (!decltype(zero_distinct)::value && u == (1ULL << 63)) u = 0;  // -0.0 as +0.0
            // double_to_radix without a branch on the sign.
            return u ^ ((0u - (u >> 63)) | (1ULL << 63));
        };

        uint32_t* const vpar = v_parent.data();
        uint8_t* const vpair = v_pair.data();
        ScanFlags* const flags = worker_flags.data();
        cubicalripser::parallel_blocks(
            nvert, workers,
            [g, vpar, vpair, flags, edge_key](
                unsigned w, size_t begin, size_t end) {
                ScanFlags f;
                auto note = [&f, &g](double t) {
                    if (!(t < g.threshold)) {
                        // In 2D without a threshold below DBL_MAX, the edges
                        // at the threshold were sorted with the others, and
                        // their births, DBL_MAX or inf, are not integers in
                        // [0, 65535]; 1D input always left them out.
                        if (!g.one_dim && !(g.threshold < DBL_MAX)) f.small_int = false;
                        return;
                    }
                    uint32_t bucket;
                    f.small_int = f.small_int && try_uint_bucket(t, 0xffffu, bucket);
                    uint64_t u;
                    std::memcpy(&u, &t, sizeof(u));
                    f.neg_zero = f.neg_zero || (u == (1ULL << 63));
                };
                // v is paired with `other`, across edge `which`, if it is the
                // younger: of births b (its own) and c, or then of index.
                auto settle = [&](uint32_t self, uint32_t other, uint8_t which, double b, double c) {
                    const bool paired = b > c || (!(b < c) && self > other);
                    vpar[self] = paired ? other : self;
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
                        vpar[self] = self;
                        vpair[self] = V_NONE;
                    }
                };
                uint32_t vx = static_cast<uint32_t>(begin % g.VH);
                uint32_t vy = static_cast<uint32_t>(begin / g.VH);
                size_t v = begin;
                while (v < end) {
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
            });

        if (!want_h1 || nsq == 0) return merged_flags();

        uint32_t* const spar = s_parent.data();
        uint8_t* const spair = s_pair.data();
        uint8_t* const sparity = s_parity.empty() ? nullptr : s_parity.data();
        const uint32_t near_id = outside_id;
        const uint32_t far_id = outside_far;
        cubicalripser::parallel_blocks(
            nsq, workers,
            [g, spar, spair, sparity, edge_key, near_id, far_id](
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
                    spar[self] = paired ? best_other : self;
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
                        spar[self] = paired ? other : self;
                        spair[self] = paired ? which : S_NONE;
                        if (sparity != nullptr) sparity[self] = 0;
                    }
                };
                uint32_t sx = static_cast<uint32_t>(begin % g.SH);
                uint32_t sy = static_cast<uint32_t>(begin / g.SH);
                size_t s = begin;
                while (s < end) {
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
            });
        return merged_flags();
    };

    // The comparison of the scan must be the sort's, which is known only once
    // every edge birth has been seen; guess it from the first pixel (integer
    // images sort by counting), and scan again in the rare case that the guess
    // was wrong where it matters: a birth of -0.0 under the other sort.
    uint32_t first_bucket;
    const bool guess_distinct = !try_uint_bucket(pix_data[0], 0xffffu, first_bucket);
    ScanFlags flags = guess_distinct ? find_apparent_pairs(std::true_type{})
                                     : find_apparent_pairs(std::false_type{});
    if (!flags.irregular && flags.neg_zero && guess_distinct == flags.small_int) {
        flags = guess_distinct ? find_apparent_pairs(std::false_type{})
                               : find_apparent_pairs(std::true_type{});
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
    const bool use_squares = want_h1 && nsq > 0;
    const uint8_t* const vpair = v_pair.data();
    const uint8_t* const spair = s_pair.data();
    // Calls emit(t, coord) for the critical edges in [begin, end) of the edge
    // scan.
    auto for_critical_edges = [g, vpair, spair, use_squares, n_xedges](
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
            while (i < stop) {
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
            while (i < stop) {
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
            });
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
            });
    }
    std::vector<uint8_t>().swap(v_pair);
    std::vector<uint8_t>().swap(s_pair);

    // The sort the full edge list would have had: counting when every birth
    // below the threshold is an integer in [0, 65535], radix otherwise (with
    // NaN, the critical edges are all the edges and decide it themselves).
    if (all_critical || flags.small_int) {
        sort_keys_by_t(edges, workers);
    } else {
        radix_sort_by_t(edges, workers);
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
        return pairs;
    };

    // The working arrays are freed before the pairs are copied out.
    auto release_work = [&]() {
        std::vector<SortKey>().swap(edges);
        std::vector<uint32_t>().swap(v_parent);
        std::vector<uint32_t>().swap(s_parent);
        std::vector<uint8_t>().swap(s_parity);
    };
    auto append = [&writepairs](std::vector<WritePairs>& pairs) {
        writepairs.insert(writepairs.end(), pairs.begin(), pairs.end());
        std::vector<WritePairs>().swap(pairs);
    };

    if (!want_h1) {
        auto h0_pairs = compute_h0_pairs();
        release_work();
        if (writepairs.empty()) writepairs.swap(h0_pairs);
        else append(h0_pairs);
        return;
    }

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
        return pairs;
    };

    std::vector<WritePairs> h0_pairs;
    std::vector<WritePairs> h1_pairs;
    // H0 here and H1 on a second thread.  If that thread cannot be started,
    // H1 runs here after H0; an exception in either is rethrown here.
    cubicalripser::parallel_blocks(2, 2, [&](unsigned, size_t begin, size_t) {
        if (begin == 0) h0_pairs = compute_h0_pairs();
        else h1_pairs = compute_h1_pairs();
    });

    std::vector<WritePairs> h2_pairs;
    if constexpr (Periodic) {
        if (torus && config.maxdim >= 2) {
            // The class of the 2-torus, born when its last square enters:
            // the last in the order of the general algorithm, of largest
            // birth and then smallest index.
            // On the torus the squares are numbered 0, ..., nsq - 1.
            size_t last = 0;
            double last_birth = g.square_birth(0);
            for (size_t i = 1; i < nsq; ++i) {
                const double b = g.square_birth(static_cast<uint32_t>(i));
                if (b > last_birth) { last = i; last_birth = b; }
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
    release_work();
    writepairs.reserve(writepairs.size() + h0_pairs.size() + h1_pairs.size() + h2_pairs.size());
    append(h0_pairs);
    append(h1_pairs);
    append(h2_pairs);
}

} // namespace

void compute_PH_2d(DenseCubicalGrids* dcg,
                   std::vector<WritePairs>& writepairs,
                   const Config& config) {
    if (config.periodic == 0) {
        compute_PH_2d_impl<false>(dcg, writepairs, config);
    } else {
        compute_PH_2d_impl<true>(dcg, writepairs, config);
    }
}
