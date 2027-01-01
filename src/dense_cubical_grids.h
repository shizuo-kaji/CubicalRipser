// SPDX-License-Identifier: LGPL-3.0-or-later
/* dense_cubical_grids.h

This file is part of CubicalRipser
Copyright 2017-2018 Takeki Sudo and Kazushi Ahara.
Modified by Shizuo Kaji

This program is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE.  See the GNU Lesser General Public License for more details.
You should have received a copy of the GNU Lesser General Public License along
with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

#pragma once

#include <string>
#include <vector>
#include <iostream>
#include <memory>
#include <array>
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <stdexcept>
#include <type_traits>

#include "config.h"
#include "cube.h"
#include "cubical_cells.h"
#include "parallel.h"

using namespace std;

template<typename T>
class NDArray {
private:
    std::unique_ptr<T[]> data_; // left uninitialized: fillValues sets every value
    std::vector<size_t> strides_;

public:
    const T *data() const { return data_.get(); }
    T *data() { return data_.get(); }
    size_t stride(size_t i) const { return strides_[i]; }

    NDArray(std::initializer_list<size_t> dims) {
        size_t total_size = 1;
        strides_.resize(dims.size());

        // Calculate strides (row-major order)
        for (int i = dims.size() - 1; i >= 0; --i) {
            strides_[i] = total_size;
            total_size *= dims.begin()[i];
        }
        data_.reset(new T[total_size]);
    }

    template<typename... Indices>
    T& operator()(Indices... indices) {
        std::array<size_t, sizeof...(indices)> idx_array = {static_cast<size_t>(indices)...};
        size_t flat_index = 0;
        for (size_t i = 0; i < idx_array.size(); ++i) {
            flat_index += idx_array[i] * strides_[i];
        }
        return data_[flat_index];
    }

    template<typename... Indices>
    const T& operator()(Indices... indices) const {
        std::array<size_t, sizeof...(indices)> idx_array = {static_cast<size_t>(indices)...};
        size_t flat_index = 0;
        for (size_t i = 0; i < idx_array.size(); ++i) {
            flat_index += idx_array[i] * strides_[i];
        }
        return data_[flat_index];
    }
};

class DenseCubicalGrids{
public:
	Config *config;
	const double threshold;
	uint8_t dim;
	const uint32_t img_x, img_y, img_z, img_w;
	uint32_t ax, ay, az, aw;
    uint32_t axy, axyz;
	std::unique_ptr<NDArray<double>> dense;
	// Contiguous 1D/2D double buffer allocated without zero-initialization,
	// since fillValues writes every element across worker blocks.
	class PlanarBuffer {
	private:
		std::unique_ptr<double[]> data_;
		size_t size_{0};

	public:
		const double *data() const noexcept { return data_.get(); }
		double *data() noexcept { return data_.get(); }
		size_t size() const noexcept { return size_; }
		bool empty() const noexcept { return size_ == 0; }

		void allocate(size_t n) {
			data_.reset(n ? new double[n] : nullptr);
			size_ = n;
		}

		void clear() noexcept {
			data_.reset();
			size_ = 0;
		}

		void swap(PlanarBuffer &other) noexcept {
			data_.swap(other.data_);
			std::swap(size_, other.size_);
		}
	};

    PlanarBuffer planar_fastpath_dense;

	// Birth evaluation over `dense` (see cubical_cells.h), set up by
	// build_birth_stencils() once the padded array exists.
	const bool tconstruction_;
	const double *birth_base_{nullptr};
	int64_t birth_stride_[4]{0, 0, 0, 0};
	cubical_cells::CellStencil stencil_[5][cubical_cells::kMaxTypes];

	template <bool T>
	static double fold_stencil(const double *p, const cubical_cells::CellStencil &st) {
		switch (st.count) {
		case 1: return fold<1, T>(p, st.offset);
		case 2: return fold<2, T>(p, st.offset);
		case 4: return fold<4, T>(p, st.offset);
		case 8: return fold<8, T>(p, st.offset);
		default: return fold<16, T>(p, st.offset);
		}
	}

	void build_birth_stencils() {
		const bool four_d = dim == 4;
		birth_base_ = dense->data();
		for (int a = 0; a < 4; ++a)
			birth_stride_[a] = a < (four_d ? 4 : 3) ? static_cast<int64_t>(dense->stride(static_cast<size_t>(a))) : 0;
		cubical_cells::build_stencils(tconstruction_, four_d, birth_stride_, stencil_);
	}

	// Releases the copied grid values while preserving dimensions and axis
	// metadata; cell/stencil queries must not be called afterwards.
	void release_values() noexcept {
		birth_base_ = nullptr;
		dense.reset();
		planar_fastpath_dense.clear();
	}

    // Overloaded constructor allowing explicit shape initialization
    DenseCubicalGrids(Config&, uint8_t dim, uint32_t ax, uint32_t ay = 1, uint32_t az = 1, uint32_t aw = 1);
	~DenseCubicalGrids() = default; // NDArray uses RAII, no manual cleanup needed

	// Pointer to the padded value at a cell's anchor.  The +1 padding shift is
	// done in uint32_t, so a coface at -1 (UINT32_MAX) lands on padding 0.
	const double *cell_ptr(uint32_t x, uint32_t y, uint32_t z, uint32_t w) const {
		return birth_base_ +
		    static_cast<int64_t>(static_cast<uint32_t>(x + 1)) * birth_stride_[0] +
		    static_cast<int64_t>(static_cast<uint32_t>(y + 1)) * birth_stride_[1] +
		    static_cast<int64_t>(static_cast<uint32_t>(z + 1)) * birth_stride_[2] +
		    static_cast<int64_t>(static_cast<uint32_t>(w + 1)) * birth_stride_[3];
	}
	int64_t stride(int axis) const { return birth_stride_[axis]; }
	bool tconstruction() const { return tconstruction_; }
	const cubical_cells::CellStencil &stencil(uint8_t cell_dim, uint8_t cm) const {
		return stencil_[cell_dim][cm];
	}

	// Fold of p[o[0]], ..., p[o[N-1]] by max (V) or min (T), as a balanced
	// tree.
	template <int N, bool T>
	static double fold(const double *p, const int32_t *o) {
		if constexpr (N == 1) {
			return p[o[0]];
		} else {
			const double a = fold<N / 2, T>(p, o);
			const double b = fold<N / 2, T>(p, o + N / 2);
			if constexpr (T) return (a < b) ? a : b;
			else return (a < b) ? b : a;
		}
	}

	// Birth of the cell of dimension cell_dim and type cm whose anchor value
	// is at p (see cubical_cells.h).
	double birth_at(const double *p, uint8_t cell_dim, uint8_t cm) const {
		const cubical_cells::CellStencil &st = stencil_[cell_dim][cm];
		return tconstruction_ ? fold_stencil<true>(p, st) : fold_stencil<false>(p, st);
	}
	double getBirth(uint32_t x, uint32_t y, uint32_t z, uint32_t w, uint8_t cm, uint8_t cell_dim) const {
		return birth_at(cell_ptr(x, y, z, w), cell_dim, cm);
	}

	// Calls emit(birth, x, y, z, w) for every cell of dimension cell_dim and
	// type cm with birth below the threshold, in the order of x, y, z, w
	// (x fastest).  Under the V-construction the anchor is one of a cell's
	// vertices, so a cell anchored at the threshold never enters: one value
	// decides it.  The scan tests it only with a threshold under the
	// V-construction; otherwise the loop is the plain one.
	template <typename Emit>
	void for_each_cell(uint8_t cell_dim, uint8_t cm, Emit &&emit) const {
		auto scan = [&](auto skip_by_anchor) {
			for (uint32_t w = 0; w < aw; ++w) {
				for (uint32_t z = 0; z < az; ++z) {
					for (uint32_t y = 0; y < ay; ++y) {
						for (uint32_t x = 0; x < ax; ++x) {
							if (decltype(skip_by_anchor)::value &&
							    *cell_ptr(x, y, z, w) >= threshold) {
								continue;
							}
							const double birth = getBirth(x, y, z, w, cm, cell_dim);
							if (birth < threshold) emit(birth, x, y, z, w);
						}
					}
				}
			}
		};
		if (!tconstruction_ && threshold < DBL_MAX) {
			scan(std::true_type{});
		} else {
			scan(std::false_type{});
		}
	}

	// True when the two ends of input axis `axis` are identified.
	bool periodic(int axis) const { return ((config->periodic >> axis) & 1) != 0; }

	// Highest dimension that can carry homology: dim - 1, or dim when every
	// axis is periodic (the d-torus has a d-dimensional class).
	uint8_t max_homology_dim() const {
		const uint8_t all = static_cast<uint8_t>((1u << dim) - 1u);
		return static_cast<uint8_t>((config->periodic & all) == all ? dim : dim - 1);
	}

	// A voxel one step past either end of a periodic axis, wrapped back into
	// the grid.
	std::array<uint32_t, 4> wrap_voxel(std::array<uint32_t, 4> v) const {
		if (config->periodic != 0) {
			const uint32_t n[4] = {ax, ay, az, aw};
			uint32_t *c = v.data();
			for (int a = 0; a < 4; ++a) {
				if (!periodic(a)) continue;
				if (c[a] == UINT32_MAX) c[a] = n[a] - 1;
				else if (c[a] == n[a]) c[a] = 0;
			}
		}
		return v;
	}

	// Number of types of cell_dim-cells in this grid.  A 2D image under the
	// T-construction is stored with one layer of voxels, which has no
	// out-of-plane cells.
	uint8_t cell_type_count(uint8_t cell_dim) const {
		if (config->tconstruction && az == 1 && dim < 4) {
			static const uint8_t planar[5] = {1, 2, 1, 0, 0};
			return cell_dim < 5 ? planar[cell_dim] : 0;
		}
		return cubical_cells::type_count(dim == 4, cell_dim);
	}

	// Voxel whose value is the birth of the cell_dim-cell c, as (x, y, z, w):
	// the first, in a fixed order, among the cell's vertices (V) or the top
	// cells containing it (T) with that value.
	std::array<uint32_t, 4> ParentVoxel(uint8_t cell_dim, const Cube &c) const {
		const bool four_d = dim == 4;
		const uint8_t axes = cubical_cells::axes_of(four_d, cell_dim, c.m());
		auto belongs = [&](const int8_t *r) {
			for (int a = 0; a < 4; ++a) {
				const bool spans = ((axes >> a) & 1) != 0;
				if (r[a] != 0 && r[a] != (tconstruction_ ? -1 : 1)) return false;
				if (r[a] != 0 && spans == tconstruction_) return false;
			}
			return true;
		};
		uint8_t count = 0;
		const int8_t (*order)[4] =
		    cubical_cells::parent_voxel_order(tconstruction_, four_d, count);
		const double *anchor = cell_ptr(c.x(), c.y(), c.z(), c.w());
		for (uint8_t i = 0; i < count; ++i) {
			const int8_t *r = order[i];
			if (!belongs(r)) continue;
			if (c.birth == anchor[r[0] * birth_stride_[0] + r[1] * birth_stride_[1] +
			                      r[2] * birth_stride_[2] + r[3] * birth_stride_[3]]) {
				return wrap_voxel({c.x() + static_cast<uint32_t>(r[0]), c.y() + static_cast<uint32_t>(r[1]),
				                   c.z() + static_cast<uint32_t>(r[2]),
				                   dim == 4 ? c.w() + static_cast<uint32_t>(r[3]) : 0u});
			}
		}
		cerr << "parent voxel not found!" << endl;
		return {0, 0, 0, 0};
	}

	template <typename Input>
	void gridFromArray(const Input *arr, bool fortran_order) {
		validateShape();
		fillValues(arr, fortran_order);
		// T-construction (the number of vertices = that of the top cells plus one, in each dimension;
		// equal to it along a periodic axis)
		if(config->tconstruction){
			if(dim>3 && !periodic(3)) aw++;
			if(dim>2 && !periodic(2)) az++;
			if(!periodic(0)) ax++;
			if(!periodic(1)) ay++;
		}
		axy = ax * ay;
		axyz = ax * ay * az;
	}

	// True when the 1D/2D path (compute_PH_2d in ph_2d.cpp) computes this
	// grid: 1D or 2D input, except 1D input with a periodic axis, which the
	// general algorithm computes.  For 2D input, top_dim (ALEXANDER) takes
	// the H_1-only dual sweep of ph_2d.cpp as well.
	bool takes2dPath() const {
		return dim <= 2 && az == 1 && aw == 1 &&
		       (config->periodic == 0 || dim == 2);
	}

	// True when no Cube is built for this grid: the 1D/2D path uses its own
	// 31-bit packing, so the 15-bit Cube encoding does not bound it, unless
	// compute_homology_representatives() builds Cubes for every cell.
	bool usesPlanarFastPath() const {
		return takes2dPath() && !config->representatives;
	}

	// Reject degenerate empty axes, and shapes the 15-bit cell encoding in Cube
	// cannot represent.  Every entry point (the CLI and the Python binding
	// alike) funnels through gridFromArray, so this single check covers them all
	// and runs once per computation.
	void validateShape() const {
		const uint32_t axes[4] = {ax, ay, az, aw};
		const bool cube_encoded = !usesPlanarFastPath();
		for (int i = 0; i < 4; ++i) {
			if (axes[i] == 0) {
				throw std::invalid_argument(
					"input axis " + std::to_string(i) +
					" has length 0; every axis must be non-empty");
			}
			if (periodic(i) && axes[i] < 2) {
				throw std::invalid_argument(
					"input axis " + std::to_string(i) +
					" has length 1; a periodic axis needs length at least 2");
			}
			if (cube_encoded && axes[i] > CUBE_MAX_AXIS) {
				throw std::invalid_argument(
					"input axis " + std::to_string(i) + " has length " +
					std::to_string(axes[i]) + ", which exceeds the maximum " +
					std::to_string(CUBE_MAX_AXIS) +
					" supported for this computation (the cell coordinate "
					"encoding uses 15 bits per axis)");
			}
		}
	}

private:
    // A padded axis has one outer layer and optionally an inner frame.
    bool hasFrame(int a, uint32_t n, bool embedded) const {
        return embedded && !periodic(a) && (a < 2 ? a < dim : n > 1);
    }

	// A NaN value is neither below nor above any other, so it has no place
	// in the filtration: the copies below reject input with one, as a NaN
	// threshold is rejected.  They test every value and throw after the
	// loop, which keeps the loop free of branches; only then is the input
	// searched again, for the index of its first NaN in memory order.
	template <typename Input>
	[[noreturn]] void reject_nan(const Input *arr, bool fortran_order) const {
		const uint32_t n[4] = {img_x, img_y, img_z, img_w};
		const size_t count = static_cast<size_t>(n[0]) * n[1] * n[2] * n[3];
		size_t i = 0;
		while (i < count && arr[i] == arr[i]) ++i;
		size_t c[4];
		size_t rest = i;
		if (fortran_order) {
			for (int a = 0; a < 4; ++a) { c[a] = rest % n[a]; rest /= n[a]; }
		} else {
			for (int a = 3; a >= 0; --a) { c[a] = rest % n[a]; rest /= n[a]; }
		}
		std::string index;
		for (int a = 0; a < dim; ++a) index += (a > 0 ? ", " : "") + std::to_string(c[a]);
		if (dim == 1) index += ",";
		throw std::invalid_argument(
			"input value at index (" + index + ") is NaN, which has no place in a "
			"filtration; replace NaN values before computing");
	}

	template <typename Input>
	void fillValues(const Input *arr, bool fortran_order) {
		const bool embedded = config->embedded;
		const double sgn = embedded ? -1 : 1;
        if (usesPlanarFastPath()) {
            const double frame = std::min(-DBL_MAX, threshold);
            const uint32_t X = img_x;
            const uint32_t Y = img_y;
            const uint32_t fx = hasFrame(0, X, embedded) ? 1u : 0u;
            const uint32_t fy = hasFrame(1, Y, embedded) ? 1u : 0u;
            const uint32_t P = X + 2u * fx;
            const uint32_t Q = Y + 2u * fy;
            const size_t planar_size =
                static_cast<size_t>(P) * static_cast<size_t>(Q);
            planar_fastpath_dense.allocate(planar_size);

            std::atomic<bool> any_nan{false};
            const unsigned workers = cubicalripser::worker_count(
                config->num_threads, planar_size, size_t{1} << 16);
            double* const dst_base = planar_fastpath_dense.data();
            if (fx == 0u && fy == 0u) {
                auto arrIndexC2D = [&](uint32_t ox, uint32_t oy) -> size_t {
                    return static_cast<size_t>(oy) +
                           static_cast<size_t>(Y) * static_cast<size_t>(ox);
                };
                if (fortran_order || Y == 1u || X == 1u) {
                    cubicalripser::parallel_blocks(
                        planar_size, workers,
                        [&](unsigned, size_t begin, size_t end) {
                            bool nan = false;
                            for (size_t i = begin; i < end; ++i) {
                                if ((i - begin) % (size_t{1} << 20) == 0) {
                                    cubicalripser::check_interrupt(config->interrupt);
                                }
                                const double v = arr[i];
                                nan |= v != v;
                                dst_base[i] = std::min(sgn * v, threshold);
                            }
                            if (nan) any_nan.store(true, std::memory_order_relaxed);
                        },
                        config->interrupt);
                } else {
                    // The storage has x fastest, as a Fortran-ordered input has.  A
                    // 2D C-ordered input is read across its rows, in square tiles
                    // whose rows stay in cache.
                    constexpr uint32_t tile = 64;
                    const uint32_t nx = (X - 1u) / tile + 1u;
                    const uint32_t ny = (Y - 1u) / tile + 1u;
                    const size_t n_tiles = static_cast<size_t>(nx) * ny;
                    cubicalripser::parallel_blocks(
                        n_tiles, workers,
                        [&](unsigned, size_t begin, size_t end) {
                            bool nan = false;
                            for (size_t t = begin; t < end; ++t) {
                                if ((t - begin) % 256u == 0) {
                                    cubicalripser::check_interrupt(config->interrupt);
                                }
                                const uint32_t tx = static_cast<uint32_t>(t % nx);
                                const uint32_t ty = static_cast<uint32_t>(t / nx);
                                const uint32_t x0 = tx * tile;
                                const uint32_t y0 = ty * tile;
                                const uint32_t x1 = X - x0 > tile ? x0 + tile : X;
                                const uint32_t y1 = Y - y0 > tile ? y0 + tile : Y;
                                for (uint32_t y = y0; y < y1; ++y) {
                                    double* const dst_row =
                                        dst_base + static_cast<size_t>(X) * y;
                                    for (uint32_t x = x0; x < x1; ++x) {
                                        const double v = arr[arrIndexC2D(x, y)];
                                        nan |= v != v;
                                        dst_row[x] = std::min(sgn * v, threshold);
                                    }
                                }
                            }
                            if (nan) any_nan.store(true, std::memory_order_relaxed);
                        },
                        config->interrupt);
                }
            } else {
                // Disjoint destination tiles write both the negated input and
                // its surrounding -DBL_MAX frame in one pass, keeping 1D inputs
                // and narrow 2D strips parallel without touching any cell twice.
                const bool x_fastest = fortran_order || Y == 1u;
                const uint32_t tile_x = (X == 1u) ? 64u : (x_fastest ? 4096u : 64u);
                const uint32_t tile_y = (X == 1u) ? 4096u : (x_fastest ? 16u : 64u);
                const uint32_t nx = (P - 1u) / tile_x + 1u;
                const uint32_t ny = (Q - 1u) / tile_y + 1u;
                const size_t n_tiles = static_cast<size_t>(nx) * ny;
                cubicalripser::parallel_blocks(
                    n_tiles, workers,
                    [&](unsigned, size_t begin, size_t end) {
                        bool nan = false;
                        for (size_t t = begin; t < end; ++t) {
                            if ((t - begin) % 256u == 0) {
                                cubicalripser::check_interrupt(config->interrupt);
                            }
                            const uint32_t tx = static_cast<uint32_t>(t % nx);
                            const uint32_t ty = static_cast<uint32_t>(t / nx);
                            const uint32_t dx0 = tx * tile_x;
                            const uint32_t dy0 = ty * tile_y;
                            const uint32_t dx1 = P - dx0 > tile_x ? dx0 + tile_x : P;
                            const uint32_t dy1 = Q - dy0 > tile_y ? dy0 + tile_y : Q;
                            const uint32_t cx0 = std::max(dx0, fx);
                            const uint32_t cx1 = std::min(dx1, fx + X);
                            for (uint32_t dy = dy0; dy < dy1; ++dy) {
                                double* const dst_row =
                                    dst_base + static_cast<size_t>(P) * dy;
                                if (dy < fy || dy >= fy + Y) {
                                    std::fill_n(dst_row + dx0, dx1 - dx0, frame);
                                    continue;
                                }
                                if (dx0 < fx) dst_row[0] = frame;
                                if (dx1 > fx + X) dst_row[P - 1u] = frame;
                                if (cx0 < cx1) {
                                    const uint32_t oy = dy - fy;
                                    const uint32_t ix0 = cx0 - fx;
                                    const uint32_t ix1 = cx1 - fx;
                                    if (x_fastest) {
                                        const Input* const in_row =
                                            arr + static_cast<size_t>(X) * oy;
                                        for (uint32_t ox = ix0; ox < ix1; ++ox) {
                                            const double v = in_row[ox];
                                            nan |= v != v;
                                            dst_row[ox + fx] = std::min(sgn * v, threshold);
                                        }
                                    } else {
                                        const Input* const in_col = arr + oy;
                                        for (uint32_t ox = ix0; ox < ix1; ++ox) {
                                            const double v =
                                                in_col[static_cast<size_t>(Y) * ox];
                                            nan |= v != v;
                                            dst_row[ox + fx] = std::min(sgn * v, threshold);
                                        }
                                    }
                                }
                            }
                        }
                        if (nan) any_nan.store(true, std::memory_order_relaxed);
                    },
                    config->interrupt);
            }
            if (any_nan.load(std::memory_order_relaxed)) reject_nan(arr, fortran_order);
            ax = P;
            ay = Q;
            return;
        }
		// Padded copy: an outer layer at the threshold on every axis and, when
		// embedded, an inner layer at -DBL_MAX on x, on y unless the input is
		// 1D, and on the other axes of length > 1, except periodic axes.
		// Inputs with fewer than 4 axes have no w padding.  Values at or above
		// the threshold become the threshold: cells never entering.  This
		// includes the inner layer under a threshold of -inf, where nothing
		// enters.
		const double frame = std::min(-DBL_MAX, threshold);
		const bool four_d = dim == 4;
		const uint32_t n[4] = {ax, ay, az, aw};
		uint32_t lo[4];   // index of the first input value on each axis
		uint32_t size[4]; // padded length
		for (int a = 0; a < 4; ++a) {
			if (a == 3 && !four_d) {
				lo[a] = 0;
				size[a] = 1;
			} else {
				lo[a] = hasFrame(a, n[a], embedded) ? 2 : 1;
				size[a] = n[a] + 2 * lo[a];
			}
		}
		dense = std::make_unique<NDArray<double>>(
		    std::initializer_list<size_t>{size[0], size[1], size[2], size[3]});
		// The distance in the input between neighbors along each axis.
		size_t step[4];
		if (fortran_order) {
			step[0] = 1;
			for (int a = 1; a < 4; ++a) step[a] = step[a - 1] * n[a - 1];
		} else {
			step[3] = 1;
			for (int a = 2; a >= 0; --a) step[a] = step[a + 1] * n[a + 1];
		}
		// `dense` is written row by row along its fastest axis `last`; the
		// rows are indexed by x, y and, in 4D, z.  A Fortran-ordered input has
		// x fastest and is read across its rows, in square tiles of x and
		// `last` whose rows stay in cache.
		const int last = four_d ? 3 : 2;
		const uint32_t rows_z = four_d ? size[2] : 1;
		const size_t row = size[last];
		constexpr uint32_t tile = 16;
		const uint32_t tile_x = fortran_order ? tile : 1;
		const uint32_t tile_last = fortran_order ? tile : n[last];
		auto inside = [&](int a, uint32_t c) { return c >= lo[a] && c < lo[a] + n[a]; };
		auto on_outer = [&](int a, uint32_t c) { return c == 0 || c == size[a] - 1; };
		std::atomic<bool> any_nan{false};
		const size_t rows = static_cast<size_t>(size[0]) * size[1] * rows_z;
		const unsigned workers = std::min<unsigned>(
		    cubicalripser::worker_count(config->num_threads, rows * row, size_t{1} << 16), size[0]);
		cubicalripser::parallel_blocks(size[0], workers, [&](unsigned, size_t begin, size_t end) {
			bool nan = false;
			for (uint32_t x0 = static_cast<uint32_t>(begin), x1; x0 < end; x0 = x1) {
				x1 = end - x0 > tile_x ? x0 + tile_x : static_cast<uint32_t>(end);
				for (uint32_t y = 0; y < size[1]; ++y) {
					for (uint32_t z = 0; z < rows_z; ++z) {
						double *const at = dense->data() + (static_cast<size_t>(y) * rows_z + z) * row;
						const size_t slab = static_cast<size_t>(size[1]) * rows_z * row;
						const bool outer = on_outer(1, y) || (four_d && on_outer(2, z));
						const bool input = inside(1, y) && (!four_d || inside(2, z));
						for (uint32_t x = x0; x < x1; ++x) {
							double *const out = at + x * slab;
							if (outer || on_outer(0, x)) {
								std::fill_n(out, row, threshold);
								continue;
							}
							out[0] = out[row - 1] = threshold;
							if (!(input && inside(0, x))) {
								std::fill_n(out + 1, row - 2, frame);
							} else if (lo[last] == 2) {
								out[1] = out[row - 2] = frame;
							}
						}
						if (!input) continue;
						const uint32_t in0 = std::max(x0, lo[0]), in1 = std::min(x1, lo[0] + n[0]);
						const Input *const from = arr + (y - lo[1]) * step[1] + (four_d ? (z - lo[2]) * step[2] : 0);
						for (uint32_t i0 = 0, i1; i0 < n[last]; i0 = i1) {
							i1 = n[last] - i0 > tile_last ? i0 + tile_last : n[last];
							for (uint32_t x = in0; x < in1; ++x) {
								double *const out = at + x * slab + lo[last];
								const Input *const in = from + (x - lo[0]) * step[0];
								auto copy = [&](size_t stride) {
									for (size_t i = i0; i < i1; ++i) {
										const double v = in[i * stride];
										nan |= v != v;
										out[i] = std::min(sgn * v, threshold);
									}
								};
								if (fortran_order) copy(step[last]);
								else copy(1);
							}
						}
					}
				}
			}
			if (nan) any_nan = true;
		});
		if (any_nan) reject_nan(arr, fortran_order);
		// A periodic axis has no boundary: its two padding layers repeat the
		// input's opposite ends, so a cell crossing an end takes its values
		// from the other side.  Each axis is wrapped over the whole padded
		// extent of the others, which fills the corners as well.
		for (int a = 0; a < 4; ++a) {
			if (!periodic(a)) continue;
			const size_t step = dense->stride(static_cast<size_t>(a));
			const size_t block = step * size[a];
			const size_t total = static_cast<size_t>(size[0]) * size[1] * size[2] * size[3];
			for (size_t base = 0; base < total; base += block) {
				double *slab = dense->data() + base;
				std::copy_n(slab + n[a] * step, step, slab);
				std::copy_n(slab + step, step, slab + (n[a] + 1) * step);
			}
		}
		ax = n[0] + 2 * (lo[0] - 1);
		ay = n[1] + 2 * (lo[1] - 1);
		az = n[2] + 2 * (lo[2] - 1);
		aw = four_d ? n[3] + 2 * (lo[3] - 1) : n[3];
		build_birth_stencils();
	}
};
