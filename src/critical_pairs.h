// SPDX-License-Identifier: LGPL-3.0-or-later
/* critical_pairs.h

Persistence of a 3D or 4D grid from the cells that apparent pairs leave
unpaired (see critical_pairs.cpp).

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

// The creator, of dimension dim, and the destroyer of a class as cells; the
// destroyer's index is NONE when the class never dies.
struct CellPair {
  uint8_t dim;
  Cube creator;
  Cube destroyer;
};

class CriticalPairs {
public:
  // True when this computation may handle the grid: 3D or 4D input of fewer
  // than 2^32 padded positions.
  static bool supports(const DenseCubicalGrids &dcg);

  // The grid must be built (gridFromArray).
  CriticalPairs(DenseCubicalGrids &dcg, std::vector<WritePairs> &pairs);
  // The same computation with equal births ordered by increasing packed
  // index, the order of representatives.cpp.  Gives the pairs of dimension 1
  // to maxdim whose two births differ.
  CriticalPairs(DenseCubicalGrids &dcg, std::vector<CellPair> &pairs, int maxdim,
                std::vector<Cube> *creators_dim2 = nullptr);
  ~CriticalPairs();

  // H_0.  Scans the grid for the dimensions up to config.maxdim.  False,
  // with nothing appended, when the input is left to the reduction of every
  // cell because one dimension has 2^31 or more critical cells.
  // With `windings`, for a grid of the torus with every axis of length 3 or
  // more, also gives the edges at which the cycles of the edges so far first
  // span one more dimension of H_1 of the torus over F_2.
  bool dimension0(std::vector<Cube> *windings = nullptr);
  // H_dim, for dim = 1, 2, ... in turn up to config.maxdim.  The pairs are
  // appended in the order of joint_pairs.cpp and compute_pairs.cpp, whatever
  // config.num_threads is.
  void dimension(uint8_t dim);

private:
  struct Impl;
  std::unique_ptr<Impl> impl;
};
