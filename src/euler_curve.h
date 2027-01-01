// SPDX-License-Identifier: LGPL-3.0-or-later
/* euler_curve.h

The Euler characteristic of the sublevel sets of an image, without its
persistent homology.

This file is part of CubicalRipser
Modified by Shizuo Kaji

This program is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE.  See the GNU Lesser General Public License for more details.
You should have received a copy of the GNU Lesser General Public License along
with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "interrupt.h"

// An array of 1 to 4 axes, in any memory layout (strides in elements).
template <typename Input> struct EulerImage {
  const Input *data = nullptr;
  uint8_t dim = 0;
  size_t shape[4] = {};
  int64_t stride[4] = {};
  uint8_t periodic = 0; // bit a for axis a
  bool tconstruction = false;
  int num_threads = 0;
  cubicalripser::Interrupt *interrupt = nullptr;
};

// With `average`, the means of the Euler characteristic over the bins between
// consecutive entries of the increasing `grid`; otherwise its values at them.
// The result does not depend on the number of threads.
template <typename Input>
std::vector<double> euler_curve(const EulerImage<Input> &image,
                                const std::vector<double> &grid, bool average);

// The derivative of sum_j weight[j] * mean_j by every voxel, with the means of
// euler_curve, written to `gradient` in C order.  Among equal voxels, the last
// one of a cell (V) or the first one around it (T) in C order gets the share.
template <typename Input>
void euler_gradient(const EulerImage<Input> &image, const std::vector<double> &grid,
                    const std::vector<double> &weight, double *gradient);
