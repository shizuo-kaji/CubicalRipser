// SPDX-License-Identifier: LGPL-3.0-or-later
/* vectorization.h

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

// Fill separable 1D Gaussian factors for a block of (birth, lifetime) pairs:
//   out_birth[r, j] = exp(-0.5 * ((birth[r] - birth_centers[j]) / sigma)^2)
//   out_life[r, i]  = max(lifetime[r], 0)^weight_power *
//                     exp(-0.5 * ((lifetime[r] - life_centers[i]) / sigma)^2)
// Output is independent of `num_threads` bit for bit.
void persistence_image_factors(
    const double *births, int64_t birth_stride,
    const double *lifetimes, int64_t life_stride,
    size_t count,
    const double *birth_centers, size_t n_birth_bins,
    const double *life_centers, size_t n_life_bins,
    double sigma, double weight_power,
    double *out_birth, double *out_life,
    int num_threads = 0, cubicalripser::Interrupt *interrupt = nullptr);

// Return sorted unique row indices of finite intervals of `target_dim` that
// can contribute to the top `n_layers` landscape values (or tie at layer
// `n_layers`) across strictly increasing `centers[0 .. n_bins - 1]`.
// Output is independent of `num_threads` bit for bit.
std::vector<int64_t> landscape_candidates(
    const double *dims, int64_t dim_stride,
    const double *births, int64_t birth_stride,
    const double *deaths, int64_t death_stride,
    size_t count, int64_t target_dim, double inf_cutoff,
    const double *centers, size_t n_bins, size_t n_layers,
    int num_threads = 0, cubicalripser::Interrupt *interrupt = nullptr);
