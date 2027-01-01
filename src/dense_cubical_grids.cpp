// SPDX-License-Identifier: LGPL-3.0-or-later
/* dense_cubical_grids.cpp

This file is part of CubicalRipser
Copyright 2017-2018 Takeki Sudo and Kazushi Ahara.
Modified by Shizuo Kaji

This program is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE.  See the GNU Lesser General Public License for more details.
You should have received a copy of the GNU Lesser General Public License along
with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

// The V- and T-constructions share all code; the caller selects one by
// setting config.tconstruction before constructing a DenseCubicalGrids.

#include "dense_cubical_grids.h"

DenseCubicalGrids::DenseCubicalGrids(Config& _config, uint8_t d, uint32_t x, uint32_t y, uint32_t z, uint32_t w)
    : config(&_config), threshold(_config.threshold), dim(d),
      img_x(x), img_y(y), img_z(z), img_w(w), ax(x), ay(y), az(z), aw(w),
      tconstruction_(_config.tconstruction) {
    // Before even the duality pre-scan can read the input, bound the
    // padded allocation and every signed CellStencil offset. This must
    // also cover embedded planar inputs, whose axes may exceed CUBE_MAX_AXIS.
    const uint32_t axes[4] = {x, y, z, w};
    const bool dual = config->method == ALEXANDER && dim > 2 &&
        std::all_of(axes, axes + dim, [](uint32_t n) { return n > 1; });
    if (usesPlanarFastPath()) {
        const uint64_t px = static_cast<uint64_t>(x) + (hasFrame(0, x, config->embedded) ? 2u : 0u);
        const uint64_t py = dim == 1 ? 1ULL
                                     : static_cast<uint64_t>(y) + (hasFrame(1, y, config->embedded) ? 2u : 0u);
        const uint64_t vx = px + ((tconstruction_ && !periodic(0)) ? 1u : 0u);
        const uint64_t vy = dim == 1 ? 1ULL
                                     : py + ((tconstruction_ && !periodic(1)) ? 1u : 0u);
        if (px > 0 && py > SIZE_MAX / sizeof(double) / px)
            throw std::length_error("planar grid size overflows size_t");
        if (vx > 0 && vy > ((UINT32_MAX - 2ULL) / 2ULL) / vx)
            throw std::length_error("input too large for the 1D/2D computation (at most 2^31 - 2 vertices)");
        if (!config->embedded && !dual) return;
    }

    // A top-dimension call can take either the original or the dual
    // grid, depending on the values. Allow room for either embedding.
    size_t elements = 1;
    size_t max_offset = 0;
    for (int a = dim == 4 ? 3 : 2; a >= 0; --a) {
        const unsigned padding = hasFrame(a, axes[a], config->embedded || dual) ? 4u : 2u;
        if (axes[a] > UINT32_MAX - padding ||
            elements > SIZE_MAX / sizeof(double) / (axes[a] + padding))
            throw std::length_error("padded grid size overflows the index range");
        max_offset += elements;  // one step along each axis
        elements *= axes[a] + padding;
    }
    if (dim == 4 && max_offset > INT32_MAX)
        throw std::length_error("4D stencil offset exceeds the int32 range");

    // On a torus, winding_rank_jumps indexes every vertex before the
    // usual UnionFind check. Periodic axes add no vertices to the grid.
    const unsigned all_axes = (1u << dim) - 1u;
    if (dual && (config->periodic & all_axes) == all_axes &&
        static_cast<uint64_t>(x) * y * z * w > UINT32_MAX)
        throw std::length_error("UnionFind supports at most 2^32-1 vertices");
}
