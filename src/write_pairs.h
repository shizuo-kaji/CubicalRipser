// SPDX-License-Identifier: LGPL-3.0-or-later
/* write_pairs.h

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
#include <cstdint>

// Grid coordinate of the missing destroyer of a class that never dies.
// inline: one object in every translation unit, as the templates that bind
// it to a reference need (reduce_columns.h).
inline constexpr uint32_t NO_VOXEL = UINT32_MAX;

// A persistence pair with the grid voxels of its creator and destroyer.
class WritePairs
{
public:
	uint8_t dim;
	double birth;
	double death;
	uint32_t birth_x,birth_y,birth_z,birth_w;
	uint32_t death_x,death_y,death_z,death_w;

	// User-provided empty default constructor so std::vector<WritePairs>::resize(n)
	// leaves slots uninitialized when parallel workers immediately overwrite every element.
	WritePairs() noexcept {}

	WritePairs(uint8_t _dim, double _birth, double _death, uint32_t _birth_x,uint32_t _birth_y,uint32_t _birth_z, uint32_t _birth_w, uint32_t _death_x,uint32_t _death_y,uint32_t _death_z, uint32_t _death_w)
	    : dim(_dim), birth(_birth), death(_death),
	      birth_x(_birth_x), birth_y(_birth_y), birth_z(_birth_z), birth_w(_birth_w),
	      death_x(_death_x), death_y(_death_y), death_z(_death_z), death_w(_death_w) {}
};
