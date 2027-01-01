// SPDX-License-Identifier: LGPL-3.0-or-later
/* joint_pairs.cpp

This file is part of CubicalRipser
Copyright 2017-2018 Takeki Sudo and Kazushi Ahara.
Modified by Shizuo Kaji

This program is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE.  See the GNU Lesser General Public License for more details.
You should have received a copy of the GNU Lesser General Public License along
with this program.  If not, see <http://www.gnu.org/licenses/>.
*/


#include <algorithm>
#include <array>
#include <cfloat>
#include <cstdint>
#include <limits>
#include <vector>
#include "cube.h"
#include "dense_cubical_grids.h"
#include "cubical_cells.h"
#include "union_find.h"
#include "radix_sort.h"
#include "interrupt.h"
#include "parallel.h"
#include "write_pairs.h"
#include "joint_pairs.h"

using namespace std;


// Constructor for JointPairs
JointPairs::JointPairs(DenseCubicalGrids* _dcg, vector<WritePairs>& _wp)
    : dcg(_dcg), wp(&_wp), config(_dcg->config) {}

void JointPairs::enum_edges(vector<Cube>& ctr) {
    // In 1D the T-construction is a strip one square wide: y-edges join
    // the two rows of vertices.
    const uint8_t type_count = (dcg->dim == 1 && config->tconstruction) ? 2 : dcg->dim;
    ctr.clear();
    const size_t max_edges =
        static_cast<size_t>(type_count) *
        static_cast<size_t>(dcg->ax) *
        static_cast<size_t>(dcg->ay) *
        static_cast<size_t>(dcg->az) *
        static_cast<size_t>(dcg->aw);
    const size_t total_rows =
        static_cast<size_t>(dcg->ay) * dcg->az * dcg->aw;
    const unsigned workers =
        cubicalripser::worker_count(config->num_threads, max_edges, size_t{1} << 16);
    if (workers <= 1 || total_rows < 2) {
        // Cap reserve to avoid huge upfront allocations on large grids.
        const size_t reserve_target = std::min(max_edges, static_cast<size_t>(8000000));
        ctr.reserve(reserve_target);
        // Type first, then w,z,y,x: the packed index is increasing.
        for (uint8_t m = 0; m < type_count; ++m) {
            dcg->for_each_cell(1, m, [&](double birth, uint32_t x, uint32_t y,
                                         uint32_t z, uint32_t w) {
                ctr.emplace_back(birth, x, y, z, w, m);
            });
        }
        cubicalripser::sort_cubes_from_index_order(ctr);
        return;
    }

    const uint32_t ax = dcg->ax, ay = dcg->ay, az = dcg->az;
    const int64_t sx = dcg->stride(0);
    const double threshold = dcg->threshold;
    const bool skip_anchor = !dcg->tconstruction() && threshold < DBL_MAX;
    const auto scan = [dcg = this->dcg, type_count, ax, ay, az, sx, threshold, skip_anchor,
                       interrupt = config->interrupt](size_t r_begin, size_t r_end, auto&& emit) {
        for (size_t r = r_begin; r < r_end; ++r) {
            if ((r & 63) == 0) cubicalripser::check_interrupt(interrupt);
            const uint32_t y = static_cast<uint32_t>(r % ay);
            const size_t rz = r / ay;
            const uint32_t z = static_cast<uint32_t>(rz % az);
            const uint32_t w = static_cast<uint32_t>(rz / az);
            const double *const row = dcg->cell_ptr(0, y, z, w);
            for (uint32_t x = 0; x < ax; ++x) {
                const double *const p = row + x * sx;
                if (skip_anchor && *p >= threshold) continue;
                for (uint8_t m = 0; m < type_count; ++m) {
                    const double birth = dcg->birth_at(p, 1, m);
                    if (birth < threshold) emit(birth, x, y, z, w, m);
                }
            }
        }
    };
    // Count the edges of each type on each worker, then write them in place,
    // in the order above.
    std::vector<size_t> next(static_cast<size_t>(type_count) * workers, 0);
    cubicalripser::parallel_blocks(
        total_rows, workers,
        [&scan, &next, type_count, workers](unsigned worker, size_t r_begin, size_t r_end) {
            std::array<size_t, 4> count{};
            scan(r_begin, r_end, [&count](double, uint32_t, uint32_t, uint32_t, uint32_t,
                                          uint8_t m) { ++count[m]; });
            for (uint8_t m = 0; m < type_count; ++m) {
                next[static_cast<size_t>(m) * workers + worker] = count[m];
            }
        },
        config->interrupt);
    size_t total = 0;
    for (size_t &n : next) {
        const size_t count = n;
        n = total;
        total += count;
    }
    ctr.resize(total);
    cubicalripser::parallel_blocks(
        total_rows, workers,
        [&scan, &next, type_count, workers, out = ctr.data()](unsigned worker, size_t r_begin,
                                                              size_t r_end) {
            std::array<Cube *, 4> to{};
            for (uint8_t m = 0; m < type_count; ++m) {
                to[m] = out + next[static_cast<size_t>(m) * workers + worker];
            }
            scan(r_begin, r_end, [&to](double birth, uint32_t x, uint32_t y, uint32_t z,
                                       uint32_t w, uint8_t m) {
                *to[m]++ = Cube(birth, x, y, z, w, m);
            });
        },
        config->interrupt);

    // A threshold can leave too few edges to sort on several threads.
    const unsigned sort_workers =
        cubicalripser::worker_count(config->num_threads, total, size_t{1} << 16);
    if (sort_workers <= 1 || total > std::numeric_limits<uint32_t>::max()) {
        cubicalripser::sort_cubes_from_index_order(ctr);
        return;
    }
    constexpr unsigned RADIX_BITS = 11;
    constexpr unsigned N_PASSES = 6;
    constexpr unsigned BUCKETS = 1u << RADIX_BITS;
    constexpr uint64_t MASK = BUCKETS - 1;
    std::vector<Cube> tmp(total);
    std::vector<uint32_t> histogram;
    Cube *a = ctr.data();
    Cube *b = tmp.data();
    for (unsigned pass = 0; pass < N_PASSES; ++pass) {
        const unsigned shift = pass * RADIX_BITS;
        const Cube *src = a;
        Cube *dst = b;
        if (cubicalripser::radix_pass(
                total, BUCKETS, sort_workers, histogram,
                [src, shift, MASK](size_t i) {
                    return static_cast<unsigned>(
                        (~cubicalripser::double_to_monotone_uint(src[i].birth) >> shift) & MASK);
                },
                [src, dst](size_t i, uint32_t pos) { dst[pos] = src[i]; },
                config->interrupt)) {
            std::swap(a, b);
        }
    }
    if (a != ctr.data()) ctr.swap(tmp);
}

// Compute H_0 by union-find
void JointPairs::joint_pairs_main(vector<Cube>& ctr) {
    UnionFind dset(dcg);
    uint64_t u, v = 0;
    double min_birth = config->threshold;
    uint64_t min_idx = 0;
    uint64_t merges = 0;
    // On a periodic axis the edge anchored at the last coordinate joins it to
    // the first; elsewhere such edges never enter.
    const bool periodic = config->periodic != 0;

    auto decode = [&](uint64_t idx, uint32_t& x, uint32_t& y, uint32_t& z, uint32_t& w) {
        uint64_t t = idx;
        x = t % dcg->ax; t /= dcg->ax;
        y = t % dcg->ay; t /= dcg->ay;
        z = t % dcg->az;
        w = t / dcg->az;
    };
    // Process cubes in reverse order (starting from the highest birth time)
    for (auto e = ctr.rbegin(); e != ctr.rend(); ++e) {
        if (((e - ctr.rbegin()) & 0xfffff) == 0) cubicalripser::check_interrupt(config->interrupt);
        // The vertex indices of the edge's two ends (w and its offset are 0
        // below 4D).
        const uint32_t ex = e->x();
        const uint32_t ey = e->y();
        const uint32_t ez = e->z();
        const uint32_t ew = e->w();
        const uint64_t uind = static_cast<uint64_t>(ex)
                            + static_cast<uint64_t>(dcg->ax) * ey
                            + static_cast<uint64_t>(dcg->axy) * ez
                            + static_cast<uint64_t>(dcg->axyz) * ew;

        const int8_t *off = cubical_cells::edge_offset(e->m());
        int64_t nx = static_cast<int64_t>(ex) + off[0];
        int64_t ny = static_cast<int64_t>(ey) + off[1];
        int64_t nz = static_cast<int64_t>(ez) + off[2];
        int64_t nw = static_cast<int64_t>(ew) + off[3];
        if (periodic) {
            if (nx == dcg->ax) nx = 0;
            if (ny == dcg->ay) ny = 0;
            if (nz == dcg->az) nz = 0;
            if (nw == dcg->aw) nw = 0;
        }
        const uint64_t vind = static_cast<uint64_t>(nx)
                            + static_cast<uint64_t>(dcg->ax) * static_cast<uint64_t>(ny)
                            + static_cast<uint64_t>(dcg->axy) * static_cast<uint64_t>(nz)
                            + static_cast<uint64_t>(dcg->axyz) * static_cast<uint64_t>(nw);

        u = dset.find(uind);
        v = dset.find(vind);

        if (u != v) {  // If u and v are not already connected
            double birth;
            uint64_t birth_ind;
            const uint64_t death_ind =
                dset.birthtime[uind] > dset.birthtime[vind] ? uind : vind;
            // Determine which component is younger and will be merged
            if (dset.birthtime[u] >= dset.birthtime[v]) {
                birth = dset.birthtime[u];
                birth_ind = u;
                if (dset.birthtime[v] < min_birth) {
                    min_birth = dset.birthtime[v];
                    min_idx = v;
                }
            } else {
                birth = dset.birthtime[v];
                birth_ind = v;
                if (dset.birthtime[u] < min_birth) {
                    min_birth = dset.birthtime[u];
                    min_idx = u;
                }
            }

            double death = e->birth;
            dset.link(u, v);  // Union the sets
            ++merges;

            // Record the birth-death pair if they are not equal
            if (birth != death) {
                uint32_t bx, by, bz, bw, dx, dy, dz, dw;
                decode(birth_ind, bx, by, bz, bw);
                decode(death_ind, dx, dy, dz, dw);

                if (config->tconstruction) {
                    // Both ends are vertices; locate the voxels defining
                    // their values.
                    const auto b = dcg->ParentVoxel(0, Cube(birth, bx, by, bz, bw, 0));
                    const auto d = dcg->ParentVoxel(0, Cube(death, dx, dy, dz, dw, 0));
                    wp->emplace_back(0, birth, death,
                        b[0], b[1], b[2], b[3], d[0], d[1], d[2], d[3]);
                } else {
                    wp->emplace_back(0, birth, death,
                        bx, by, bz, bw, dx, dy, dz, dw);
                }
            }
            e->index = NONE;  // Mark edge as processed
        }
    }

    // The components left at the end never die.  When every vertex below the
    // threshold is in one component, min_idx is its root; otherwise (the
    // threshold or values at DBL_MAX separate them) every root is reported.
    auto essential = [&](uint64_t root) {
        uint32_t bx, by, bz, bw;
        decode(root, bx, by, bz, bw);
        const double birth = dset.birthtime[root];
        if (config->tconstruction) {
            const auto b = dcg->ParentVoxel(0, Cube(birth, bx, by, bz, bw, 0));
            bx = b[0]; by = b[1]; bz = b[2]; bw = b[3];
        }
        wp->emplace_back(0, birth, dcg->threshold, bx, by, bz, bw,
                         NO_VOXEL, NO_VOXEL, NO_VOXEL, NO_VOXEL);
    };
    if (merges > 0 && dset.present == merges + 1) {
        essential(min_idx);
    } else {
        for (uint64_t i = 0; i < dset.birthtime.size(); ++i) {
            if (dset.birthtime[i] < dcg->threshold && dset.find(i) == i) {
                essential(i);
            }
        }
    }

    // Remove unnecessary edges and optimize storage
    if (config->maxdim == 0) {
        return;  // No higher dimension needs the remaining edges
    } else {
        auto new_end = std::remove_if(ctr.begin(), ctr.end(), [](const Cube& e) { return e.index == NONE; });
        ctr.erase(new_end, ctr.end());
        // No need to sort again since ctr was already sorted
	}
}
