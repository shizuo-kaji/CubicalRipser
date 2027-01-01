// SPDX-License-Identifier: LGPL-3.0-or-later
/* euler_curve.cpp

This file is part of CubicalRipser
Modified by Shizuo Kaji

This program is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE.  See the GNU Lesser General Public License for more details.
You should have received a copy of the GNU Lesser General Public License along
with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

#include "euler_curve.h"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>

#include "parallel.h"

// Every cell enters with one voxel: its largest vertex (V), or the smallest
// top cell around it (T), where of two equal voxels the earlier one in the cell
// or around it counts as smaller.  The Euler characteristic changes at a voxel
// v by the alternating number of the cells that enter with it.
//
// V-construction.  A cell at v goes t_a in {-1, 0, 1} steps along each axis a,
// and has dimension #{a : t_a != 0}.  It enters with v if the neighbors
// v + e, for e != 0 with e_a in {0, t_a}, are all smaller.  With M the set of
// the smaller neighbors, the change is
//     F(M) = sum over t of (-1)^#{a : t_a != 0} [every such e is in M].
// T-construction.  A face of the top cell v lies at its lower or upper side
// (t_a = -1, 1) or in its middle (0) along each axis, and has dimension
// d - #{a : t_a != 0}.  It enters with v if none of these neighbors is smaller,
// so the change is (-1)^d F(complement of M).
//
// F splits along an axis: with M_0, M_-, M_+ the parts of M at steps 0, -1, 1
// along it, and b_-, b_+ telling whether M has the neighbors one step along it,
//     F(M) = F(M_0) - b_- F(M_0 & M_-) - b_+ F(M_0 & M_+).
// For the last two axes, F is a table of the 256 sets of 8 neighbors.

namespace {

using cubicalripser::check_interrupt;
using cubicalripser::parallel_blocks;
using cubicalripser::worker_count;

// Steps along the last two axes, bit k of a ring.
constexpr int kStepY[8] = {-1, 1, 0, 0, -1, -1, 1, 1};
constexpr int kStepZ[8] = {0, 0, -1, 1, -1, 1, -1, 1};

const std::array<int8_t, 256> kRing = [] {
  std::array<int8_t, 256> table{};
  for (int m = 0; m < 256; ++m) {
    const auto b = [m](int k) { return (m >> k) & 1; };
    table[m] = static_cast<int8_t>(
        1 - b(0) - b(1) - b(2) - b(3) + b(0) * b(2) * b(4) + b(0) * b(3) * b(5) +
        b(1) * b(2) * b(6) + b(1) * b(3) * b(7));
  }
  return table;
}();

// The rows along the last axis around one of them, and its Euler changes.
template <typename Input> class Rows {
public:
  explicit Rows(const EulerImage<Input> &image)
      : image_(image), steps_w_(image.dim == 4 ? 3 : 1), steps_x_(image.dim >= 3 ? 3 : 1) {
    for (int a = 0; a < 4; ++a) {
      const int axis = a - (4 - image.dim); // of the input
      n_[a] = axis < 0 ? 1 : image.shape[axis];
      stride_[a] = axis < 0 ? 0 : image.stride[axis];
      periodic_[a] = axis >= 0 && ((image.periodic >> axis) & 1);
    }
    const size_t planes = static_cast<size_t>(steps_w_) * steps_x_;
    values_.resize(planes * 3 * (n_[3] + 2));
    ring_.resize(planes * n_[3]);
    side_.resize(planes * n_[3]);
    change_.resize(n_[3]);
  }

  size_t length() const { return n_[3]; }
  const Input *values() const { return row(steps_w_ / 2, steps_x_ / 2, 1); }
  const int8_t *changes() const { return change_.data(); }

  // Goes to row r, in C order.  A row after the previous one is faster.
  void move_to(size_t r) {
    const size_t y = r % n_[2], x = r / n_[2] % n_[1], w = r / n_[2] / n_[1];
    const bool next = r == current_ + 1 && y > 0;
    if (next) {
      newest_ = (newest_ + 1) % 3;
    }
    for (int i = 0; i < steps_w_; ++i)
      for (int j = 0; j < steps_x_; ++j)
        for (int k = next ? 2 : 0; k < 3; ++k)
          load(w, i - steps_w_ / 2, x, j - steps_x_ / 2, y, k - 1, row(i, j, k));
    current_ = r;
    const Input *v = values();
    bool nan = false;
    for (size_t z = 0; z < n_[3]; ++z) {
      nan |= v[z] != v[z];
    }
    if (nan) {
      throw std::invalid_argument("the image has a NaN value, which has no place in a filtration");
    }
    compare();
    if (steps_w_ == 3)
      evaluate<4>();
    else if (steps_x_ == 3)
      evaluate<3>();
    else
      evaluate<2>();
  }

private:
  Input *row(int i, int j, int k) {
    return const_cast<Input *>(static_cast<const Rows *>(this)->row(i, j, k));
  }
  const Input *row(int i, int j, int k) const {
    const size_t slot = static_cast<size_t>((newest_ + 1 + k) % 3);
    return values_.data() + ((static_cast<size_t>(i) * steps_x_ + j) * 3 + slot) * (n_[3] + 2) + 1;
  }

  // One step along an axis; false beyond its ends.
  bool step(int axis, size_t &at, int by) const {
    if (by < 0 && at == 0) {
      at = n_[axis] - 1;
      return periodic_[axis];
    }
    if (by > 0 && at == n_[axis] - 1) {
      at = 0;
      return periodic_[axis];
    }
    at += by;
    return true;
  }

  // Voxels beyond the ends never enter: they are infinite.
  void load(size_t w, int dw, size_t x, int dx, size_t y, int dy, Input *out) const {
    constexpr Input inf = std::numeric_limits<Input>::infinity();
    const size_t n = n_[3];
    const bool in_w = step(0, w, dw), in_x = step(1, x, dx), in_y = step(2, y, dy);
    if (!(in_w && in_x && in_y)) {
      std::fill(out - 1, out + n + 1, inf);
      return;
    }
    const Input *in = image_.data + static_cast<int64_t>(w) * stride_[0] +
                      static_cast<int64_t>(x) * stride_[1] + static_cast<int64_t>(y) * stride_[2];
    if (stride_[3] == 1) {
      std::copy(in, in + n, out);
    } else {
      for (size_t z = 0; z < n; ++z)
        out[z] = in[static_cast<int64_t>(z) * stride_[3]];
    }
    out[-1] = periodic_[3] ? out[n - 1] : inf;
    out[n] = periodic_[3] ? out[0] : inf;
  }

  // Which neighbors are smaller than each voxel of the row; larger ones for T.
  void compare() {
    const Input *v = values();
    const size_t n = n_[3];
    for (int i = 0; i < steps_w_; ++i) {
      for (int j = 0; j < steps_x_; ++j) {
        const int dw = i - steps_w_ / 2, dx = j - steps_x_ / 2;
        const int ahead = dw != 0 ? dw : dx;
        uint8_t *ring = ring_.data() + plane(i, j);
        std::fill(ring, ring + n, uint8_t{0});
        for (int k = 0; k < 8; ++k) {
          const int sign = ahead != 0 ? ahead : kStepY[k] != 0 ? kStepY[k] : kStepZ[k];
          const Input *u = row(i, j, kStepY[k] + 1) + kStepZ[k];
          const uint8_t bit = static_cast<uint8_t>(1u << k);
          if (sign < 0)
            for (size_t z = 0; z < n; ++z) ring[z] |= u[z] <= v[z] ? bit : uint8_t{0};
          else
            for (size_t z = 0; z < n; ++z) ring[z] |= u[z] < v[z] ? bit : uint8_t{0};
        }
        if (image_.tconstruction)
          for (size_t z = 0; z < n; ++z) ring[z] = static_cast<uint8_t>(~ring[z]);
        if (ahead == 0) continue;
        uint8_t *side = side_.data() + plane(i, j);
        const Input *u = row(i, j, 1);
        const uint8_t flip = image_.tconstruction ? 1 : 0;
        if (ahead < 0)
          for (size_t z = 0; z < n; ++z) side[z] = static_cast<uint8_t>(u[z] <= v[z]) ^ flip;
        else
          for (size_t z = 0; z < n; ++z) side[z] = static_cast<uint8_t>(u[z] < v[z]) ^ flip;
      }
    }
  }

  size_t plane(int i, int j) const { return (static_cast<size_t>(i) * steps_x_ + j) * n_[3]; }

  template <int Dim> void evaluate() {
    const size_t n = n_[3];
    const Input *v = values();
    const uint8_t *r[3][3] = {}, *s[3][3] = {};
    for (int i = 0; i < steps_w_; ++i)
      for (int j = 0; j < steps_x_; ++j) {
        r[i][j] = ring_.data() + plane(i, j);
        s[i][j] = side_.data() + plane(i, j);
      }
    const int sign = image_.tconstruction && Dim % 2 ? -1 : 1;
    const auto f3 = [](unsigned mid, unsigned lower, unsigned has_lower, unsigned upper,
                       unsigned has_upper) {
      int f = kRing[mid];
      if (has_lower) f -= kRing[mid & lower];
      if (has_upper) f -= kRing[mid & upper];
      return f;
    };
    for (size_t z = 0; z < n; ++z) {
      int f = 0;
      if (v[z] == std::numeric_limits<Input>::infinity()) {
        // It never enters.
      } else if (Dim == 2) {
        f = kRing[r[0][0][z]];
      } else if (Dim == 3) {
        f = f3(r[0][1][z], r[0][0][z], s[0][0][z], r[0][2][z], s[0][2][z]);
      } else {
        const unsigned mid = r[1][1][z], lower = r[1][0][z], upper = r[1][2][z];
        const unsigned has_lower = s[1][0][z], has_upper = s[1][2][z];
        f = f3(mid, lower, has_lower, upper, has_upper);
        for (int i = 0; i < 3; i += 2)
          if (s[i][1][z])
            f -= f3(mid & r[i][1][z], lower & r[i][0][z], has_lower & s[i][0][z],
                    upper & r[i][2][z], has_upper & s[i][2][z]);
      }
      change_[z] = static_cast<int8_t>(sign * f);
    }
  }

  const EulerImage<Input> &image_;
  const int steps_w_, steps_x_;
  size_t n_[4];
  int64_t stride_[4];
  bool periodic_[4];
  int newest_ = 2; // slot of the row one step ahead along the last axis but one
  size_t current_ = std::numeric_limits<size_t>::max() - 1;
  std::vector<Input> values_;
  std::vector<uint8_t> ring_, side_;
  std::vector<int8_t> change_;
};

// Entries of an increasing grid up to a value: at most it, or below it.
class Grid {
public:
  explicit Grid(const std::vector<double> &at)
      : at_(at), low_(at.front()), high_(at.back()),
        per_unit_(static_cast<double>(at.size() - 1) / (high_ - low_)) {}

  size_t at_most(double v) const {
    if (v < low_) return 0;
    if (v >= high_) return at_.size();
    size_t k = guess(v);
    while (at_[k] > v) --k;
    while (at_[k + 1] <= v) ++k;
    return k + 1;
  }
  size_t below(double v) const {
    if (v <= low_) return 0;
    if (v > high_) return at_.size();
    size_t k = guess(v);
    while (at_[k] >= v) --k;
    while (at_[k + 1] < v) ++k;
    return k + 1;
  }

private:
  // Exact for most values of an even grid; the callers correct it.
  size_t guess(double v) const {
    // In this order, min takes the first also when the product is NaN.
    return static_cast<size_t>(
        std::min(static_cast<double>(at_.size() - 2), (v - low_) * per_unit_));
  }

  const std::vector<double> &at_;
  const double low_, high_, per_unit_;
};

void check_grid(const std::vector<double> &grid, bool average) {
  if (grid.empty() || (average && grid.size() < 2)) {
    throw std::invalid_argument("the grid of an Euler curve is too short");
  }
  for (size_t i = 0; i < grid.size(); ++i) {
    if (!(grid[i] - grid[i] == 0) || (i > 0 && !(grid[i - 1] < grid[i]))) {
      throw std::invalid_argument("the grid of an Euler curve must be finite and increasing");
    }
  }
}

template <typename Input> size_t row_count(const EulerImage<Input> &image) {
  size_t count = 1;
  for (int a = 0; a + 1 < image.dim; ++a) {
    count *= image.shape[a];
  }
  return count;
}

// Runs visit(block, rows, r) for every row r, after rows.move_to(r).  Blocks
// are the same for any number of threads, and so are sums taken by block.
template <typename Input, typename Visit>
void for_each_row(const EulerImage<Input> &image, size_t blocks, Visit visit) {
  const size_t length = image.shape[image.dim - 1], count = row_count(image);
  const unsigned workers = static_cast<unsigned>(std::min<size_t>(
      blocks, worker_count(image.num_threads, count * length, size_t{1} << 15)));
  parallel_blocks(
      blocks, workers,
      [&](unsigned, size_t begin, size_t end) {
        Rows<Input> rows(image);
        for (size_t block = begin; block < end; ++block) {
          for (size_t r = count * block / blocks; r < count * (block + 1) / blocks; ++r) {
            check_interrupt(image.interrupt);
            rows.move_to(r);
            visit(block, rows, r);
          }
        }
      },
      image.interrupt);
}

// With `entries` sums per block, all blocks together keep at most 2^22, or
// those of one block.
template <typename Input> size_t block_count(const EulerImage<Input> &image, size_t entries) {
  const size_t most = std::max<size_t>(1, std::min<size_t>(256, (size_t{1} << 22) / entries));
  return std::min(most, row_count(image));
}

} // namespace

template <typename Input>
std::vector<double> euler_curve(const EulerImage<Input> &image, const std::vector<double> &grid,
                                bool average) {
  check_grid(grid, average);
  const size_t points = grid.size();
  const size_t blocks = block_count(image, points + 1);
  // Changes by the number of grid entries they come after and, for averages,
  // the integral of each over the rest of its bin.
  std::vector<int64_t> changes(blocks * (points + 1));
  std::vector<double> rest(average ? blocks * (points + 1) : 0);
  // A grid of one point has no spacing to guess from; give it a second one.
  std::vector<double> at = grid;
  if (points == 1) at.push_back(std::numeric_limits<double>::max());
  const Grid positions(at);
  for_each_row(image, blocks, [&](size_t block, const Rows<Input> &rows, size_t) {
    const Input *v = rows.values();
    const int8_t *change = rows.changes();
    int64_t *const sums = changes.data() + block * (points + 1);
    double *const areas = average ? rest.data() + block * (points + 1) : nullptr;
    for (size_t z = 0; z < rows.length(); ++z) {
      if (change[z] == 0) continue;
      const double value = v[z];
      if (average) {
        const size_t k = positions.at_most(value);
        sums[k] += change[z];
        if (k > 0 && k < points) areas[k] += change[z] * (grid[k] - value);
      } else {
        sums[std::min(positions.below(value), points)] += change[z];
      }
    }
  });
  std::vector<double> curve(average ? points - 1 : points);
  int64_t level = 0;
  for (size_t j = 0; j < curve.size(); ++j) {
    for (size_t block = 0; block < blocks; ++block)
      level += changes[block * (points + 1) + j];
    curve[j] = static_cast<double>(level);
    if (average) {
      double area = 0;
      for (size_t block = 0; block < blocks; ++block)
        area += rest[block * (points + 1) + j + 1];
      curve[j] += area / (grid[j + 1] - grid[j]);
    }
  }
  return curve;
}

template <typename Input>
void euler_gradient(const EulerImage<Input> &image, const std::vector<double> &grid,
                    const std::vector<double> &weight, double *gradient) {
  check_grid(grid, true);
  if (weight.size() + 1 != grid.size()) {
    throw std::invalid_argument("an Euler curve needs one weight for every bin");
  }
  const Grid positions(grid);
  for_each_row(image, block_count(image, 1), [&](size_t, const Rows<Input> &rows, size_t r) {
    const Input *v = rows.values();
    const int8_t *change = rows.changes();
    double *const out = gradient + r * rows.length();
    for (size_t z = 0; z < rows.length(); ++z) {
      out[z] = 0;
      if (change[z] == 0) continue;
      const size_t k = positions.at_most(v[z]);
      if (k > 0 && k < grid.size())
        out[z] = -change[z] * weight[k - 1] / (grid[k] - grid[k - 1]);
    }
  });
}

template std::vector<double> euler_curve(const EulerImage<float> &, const std::vector<double> &,
                                         bool);
template std::vector<double> euler_curve(const EulerImage<double> &, const std::vector<double> &,
                                         bool);
template void euler_gradient(const EulerImage<float> &, const std::vector<double> &,
                             const std::vector<double> &, double *);
template void euler_gradient(const EulerImage<double> &, const std::vector<double> &,
                             const std::vector<double> &, double *);
