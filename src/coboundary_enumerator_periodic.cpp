// SPDX-License-Identifier: LGPL-3.0-or-later
/* coboundary_enumerator_periodic.cpp

Coface enumeration on a grid with a periodic axis.  It lives apart from
coboundary_enumerator.cpp so that the enumeration without periodic axes, which
the reduction calls for every coface, keeps its code and inlining.

This file is part of CubicalRipser
Copyright 2017-2018 Takeki Sudo and Kazushi Ahara.
Modified by Shizuo Kaji

This program is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE.  See the GNU Lesser General Public License for more details.
You should have received a copy of the GNU Lesser General Public License along
with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

#include <cstdint>

#include "coboundary_enumerator.h"
#include "cube.h"
#include "cubical_cells.h"
#include "dense_cubical_grids.h"

// The rows of each coface table come in pairs of the same type, anchored at
// the cube and one step back on one axis.
void CoboundaryEnumerator::init_periodic() {
    last[0] = dcg->ax - 1;
    last[1] = dcg->ay - 1;
    last[2] = dcg->az - 1;
    last[3] = dcg->aw - 1;
    const bool four_d = dcg->dim >= 4;
    for (uint8_t m = 0; m < cubical_cells::type_count(four_d, dim); ++m) {
        uint8_t count = 0;
        const int8_t (*cofaces)[5] = cubical_cells::coface_table(four_d, dim, m, count);
        for (uint8_t k = 0; k < count / 2; ++k) {
            for (uint8_t a = 0; a < 4; ++a) {
                if (cofaces[2 * k + 1][a] == -1) pair_axis[m][k] = a;
            }
        }
    }
}

void CoboundaryEnumerator::set_wrapped() {
    const uint32_t c[4] = {cube.x(), cube.y(), cube.z(), cube.w()};
    wrapped = 0;
    for (uint8_t k = 0; k < table_count / 2; ++k) {
        const uint8_t a = pair_axis[cube.m()][k];
        if (c[a] == 0 && dcg->periodic(a)) wrapped |= static_cast<uint8_t>(1u << k);
    }
}

// As scan<N, T>, with two differences.  The cofaces must be visited in
// decreasing index order, which the reduction's emergent pairs rely on (the
// first one with the cube's birth is the pivot); the table lists them in that
// order, but a pair whose second coface wraps around to the last coordinate
// has the larger index second, so it is visited reversed.  And that coface's
// coordinate -1 becomes the last one.  (Only on a periodic axis does a coface
// at -1 enter: its values come from the padding that repeats the far end.)
template <int N, bool T>
bool CoboundaryEnumerator::scan_periodic() {
    const double threshold = dcg->threshold;
    const uint8_t coface_dim = static_cast<uint8_t>(dim + 1);
    for (uint8_t i = position; i < table_count; ++i) {
        const uint8_t row = static_cast<uint8_t>(i ^ ((wrapped >> (i / 2)) & 1u));
        const int8_t *off = table_offsets[row];
        const uint8_t nm = static_cast<uint8_t>(off[4]);
        const double birth = DenseCubicalGrids::fold<N, T>(
            anchor_ptr + delta[row], dcg->stencil(coface_dim, nm).offset);
        if (birth != threshold) {
            uint32_t c[4] = {cube.x() + static_cast<uint32_t>(off[0]),
                             cube.y() + static_cast<uint32_t>(off[1]),
                             cube.z() + static_cast<uint32_t>(off[2]),
                             cube.w() + static_cast<uint32_t>(off[3])};
            for (int a = 0; a < 4; ++a) {
                if (c[a] == UINT32_MAX) c[a] = last[a];
            }
            nextCoface = Cube(birth, c[0], c[1], c[2], c[3], nm);
            position = i + 1;
            return true;
        }
    }
    return false;
}

bool CoboundaryEnumerator::hasNextCofacePeriodic() {
    const uint8_t n = dcg->stencil(static_cast<uint8_t>(dim + 1),
                                   static_cast<uint8_t>(table_offsets[0][4])).count;
    const bool t = dcg->tconstruction();
    switch (n) {
    case 1: return t ? scan_periodic<1, true>() : scan_periodic<1, false>();
    case 2: return t ? scan_periodic<2, true>() : scan_periodic<2, false>();
    case 4: return t ? scan_periodic<4, true>() : scan_periodic<4, false>();
    case 8: return t ? scan_periodic<8, true>() : scan_periodic<8, false>();
    default: return t ? scan_periodic<16, true>() : scan_periodic<16, false>();
    }
}
