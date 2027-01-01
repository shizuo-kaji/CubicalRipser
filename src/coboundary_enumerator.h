// SPDX-License-Identifier: LGPL-3.0-or-later
/* coboundary_enumerator.h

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
#include "cube.h"
#include <cstdint>

class DenseCubicalGrids;

class CoboundaryEnumerator {
private:
  uint8_t position;
  uint8_t start_position;   // where every coface search starts
  uint8_t dim;
  uint8_t table_count;
  bool periodic;            // some axis wraps around
  uint8_t wrapped;          // see pair_axis
  DenseCubicalGrids *dcg;
  const int8_t (*table_offsets)[5];
  const double *anchor_ptr; // padded value at the cube's anchor
  const int64_t *delta;     // step from anchor_ptr to each coface's anchor
  int64_t deltas[6][8];     // per cube type, computed once per enumerator

  template <int N, bool T> bool scan();

public:
  Cube cube;
  Cube nextCoface;

  CoboundaryEnumerator(DenseCubicalGrids *_dcg, uint8_t dim);
  void setCoboundaryEnumerator(Cube &_s);

  bool hasNextCoface();

private:
  // Periodic grids only (coboundary_enumerator_periodic.cpp, kept out of
  // this file so that the code above stays as it is without periodic axes).
  // The cofaces come in pairs, anchored at the cube and one step back on
  // pair_axis; wrapped is bit k when pair k's second coface wraps around to
  // the last coordinate, so the pair is visited reversed.
  uint32_t last[4]; // last coordinate on each axis
  uint8_t pair_axis[6][4];

  void init_periodic();
  void set_wrapped();
  bool hasNextCofacePeriodic();
  template <int N, bool T> bool scan_periodic();
};
