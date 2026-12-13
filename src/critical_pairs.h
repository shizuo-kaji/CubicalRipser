/* critical_pairs.h

Persistence of a 3D or 4D grid from the cells that apparent pairs leave
unpaired (experimental; see critical_pairs.cpp).

This file is part of CubicalRipser
Modified by Shizuo Kaji

This program is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE.  See the GNU Lesser General Public License for more details.
You should have received a copy of the GNU Lesser General Public License along
with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "cube.h"
#include "write_pairs.h"

class DenseCubicalGrids;

class CriticalPairs {
public:
  // True when this computation may handle the grid: 3D or 4D input without
  // periodic axes or representatives, of fewer than 2^32 padded positions.
  static bool supports(const DenseCubicalGrids &dcg);

  // The grid must be built (gridFromArray).
  CriticalPairs(DenseCubicalGrids &dcg, std::vector<WritePairs> &pairs);
  ~CriticalPairs();

  // H_0.  Scans the grid for the dimensions up to config.maxdim.  False,
  // with nothing appended, when the input is left to the default computation
  // because one dimension has 2^31 or more critical cells.
  bool dimension0();
  // H_dim, for dim = 1, 2, ... in turn up to config.maxdim.  The pairs are
  // appended in the order of joint_pairs.cpp and compute_pairs.cpp, whatever
  // config.num_threads is.
  void dimension(uint8_t dim);

private:
  struct Impl;
  std::unique_ptr<Impl> impl;
};
