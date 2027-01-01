/* SPDX-License-Identifier: LGPL-3.0-or-later
 * This file is part of CubicalRipser.
 * See LICENSE and COPYING in the project root for full license terms.
 */
/* compute_pairs_modp.cpp

The column reduction (reduce_columns.h) in F_p, for a prime p other than 2
(Config::modulus, below 2^31).  The reduction, its working column, the order
of the columns, the pivot table, the cache and the emergent pairs are those
over F_2; ComputePairs::compute_pairs_main picks the field.  It is
instantiated here, apart from compute_pairs.cpp, so that the code compiled
for F_2 stays as it is.  What F_p adds (the field Fp in lazy_column.h):

- Every entry carries its coefficient, with the signs of the boundary that
  FaceSigns gives.

- A column added to the working column is multiplied by the factor that
  cancels the pivot.  That needs the coefficient of the pivot in each reduced
  column, kept in Fp::pivot_coef.  A column that is not cached is added as
  its coboundary alone, as over F_2: the reduction then repeats, on the rows
  above the pivot, the additions that reduced that column, scaled by the same
  factor (the working column has no row above its pivot), so what is added in
  all is that factor times the reduced column, which cancels the pivot.

The pivots of a reduction do not depend on the order of the additions, so the
pairs are those of any other reduction over F_p in this order.

This file is part of CubicalRipser
Modified by Shizuo Kaji

This program is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE.  See the GNU Lesser General Public License for more details.
You should have received a copy of the GNU Lesser General Public License along
with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

#include <cstdint>
#include <vector>

#include "compute_pairs.h"
#include "cube.h"
#include "lazy_column.h"
#include "reduce_columns.h"

void ComputePairs::reduce_columns_modp(vector<Cube> &ctr, size_t ctl_size,
                                       uint64_t &num_apparent_pairs) {
  reduce_columns<LazyColumn<Fp>>(ctr, ctl_size, num_apparent_pairs);
}
