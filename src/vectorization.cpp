// SPDX-License-Identifier: LGPL-3.0-or-later
/* vectorization.cpp

This file is part of CubicalRipser
Modified by Shizuo Kaji

This program is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE.  See the GNU Lesser General Public License for more details.
You should have received a copy of the GNU Lesser General Public License along
with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

#include "vectorization.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "parallel.h"

namespace {

using cubicalripser::check_interrupt;
using cubicalripser::parallel_blocks;
using cubicalripser::worker_count;

struct LandscapeCandidate {
  double key;
  int64_t row;
};

inline void insert_top_k(LandscapeCandidate *slot, size_t cap, double key,
                         int64_t row) noexcept {
  const LandscapeCandidate &worst = slot[cap - 1u];
  if (key > worst.key || (key == worst.key && row >= worst.row)) {
    return;
  }
  size_t pos = cap - 1u;
  while (pos > 0u) {
    const LandscapeCandidate &prev = slot[pos - 1u];
    if (key < prev.key || (key == prev.key && row < prev.row)) {
      slot[pos] = prev;
      --pos;
    } else {
      break;
    }
  }
  slot[pos] = {key, row};
}

} // namespace

void persistence_image_factors(
    const double *births, int64_t birth_stride,
    const double *lifetimes, int64_t life_stride,
    size_t count,
    const double *birth_centers, size_t n_birth_bins,
    const double *life_centers, size_t n_life_bins,
    double sigma, double weight_power,
    double *out_birth, double *out_life,
    int num_threads, cubicalripser::Interrupt *interrupt) {
  if (!(sigma > 0.0)) {
    throw std::invalid_argument("sigma must be positive");
  }
  if (count == 0u || n_birth_bins == 0u || n_life_bins == 0u) {
    return;
  }
  const size_t total_bins = n_birth_bins + n_life_bins;
  const size_t work =
      (count > std::numeric_limits<size_t>::max() / total_bins)
          ? std::numeric_limits<size_t>::max()
          : count * total_bins;
  const unsigned workers = worker_count(num_threads, work, size_t{1} << 16);

  const int power_kind =
      (weight_power == 1.0)   ? 1
      : (weight_power == 0.0) ? 0
      : (weight_power == 2.0) ? 2
      : (weight_power == 0.5) ? 3
                              : -1;

  parallel_blocks(
      count, workers,
      [&](unsigned, size_t begin, size_t end) {
        for (size_t r = begin; r < end; ++r) {
          if (((r - begin) & 0xfffu) == 0u) {
            check_interrupt(interrupt);
          }
          const double b = births[static_cast<int64_t>(r) * birth_stride];
          const double l = lifetimes[static_cast<int64_t>(r) * life_stride];
          const double clamped = l > 0.0 ? l : 0.0;
          double w = 1.0;
          switch (power_kind) {
          case 1:
            w = clamped;
            break;
          case 0:
            w = 1.0;
            break;
          case 2:
            w = clamped * clamped;
            break;
          case 3:
            w = std::sqrt(clamped);
            break;
          default:
            w = std::pow(clamped, weight_power);
            break;
          }

          double *const ob = out_birth + r * n_birth_bins;
          for (size_t j = 0; j < n_birth_bins; ++j) {
            const double u = (b - birth_centers[j]) / sigma;
            ob[j] = std::exp(-0.5 * (u * u));
          }
          double *const ol = out_life + r * n_life_bins;
          for (size_t i = 0; i < n_life_bins; ++i) {
            const double v = (l - life_centers[i]) / sigma;
            ol[i] = std::exp(-0.5 * (v * v)) * w;
          }
        }
      },
      interrupt);
}

std::vector<int64_t> landscape_candidates(
    const double *dims, int64_t dim_stride,
    const double *births, int64_t birth_stride,
    const double *deaths, int64_t death_stride,
    size_t count, int64_t target_dim, double inf_cutoff,
    const double *centers, size_t n_bins, size_t n_layers,
    int num_threads, cubicalripser::Interrupt *interrupt) {
  if (count == 0u || n_bins == 0u || n_layers == 0u) {
    return {};
  }
  for (size_t i = 0; i < n_bins; ++i) {
    if (!std::isfinite(centers[i]) || (i > 0u && !(centers[i - 1u] < centers[i]))) {
      throw std::invalid_argument("landscape centers must be finite and strictly increasing");
    }
  }
  if (n_layers == std::numeric_limits<size_t>::max() ||
      n_bins == std::numeric_limits<size_t>::max()) {
    throw std::length_error("landscape dimensions overflow size_t");
  }
  const size_t cap = n_layers + 1u;
  const size_t groups = n_bins + 1u;
  if (groups > std::numeric_limits<size_t>::max() / cap) {
    throw std::length_error("landscape candidate table overflows size_t");
  }
  const size_t table_len = groups * cap;
  if (table_len > std::numeric_limits<size_t>::max() - 7u) {
    throw std::length_error("landscape candidate table overflows size_t");
  }
  // Pad per-worker slices to 8 entries (128 bytes) to avoid cache-line false sharing.
  const size_t stride_len = (table_len + 7u) & ~size_t{7};

  const unsigned workers = worker_count(num_threads, count, size_t{1} << 15);
  if (stride_len > std::numeric_limits<size_t>::max() / workers) {
    throw std::length_error("landscape worker buffer overflows size_t");
  }

  constexpr double kInf = std::numeric_limits<double>::infinity();
  // Exact powers of two bounding valid int64_t conversion without UB:
  // [-2^63, 2^63). Every IEEE-754 double strictly below 2^63 is <= 2^63 - 1024 <= INT64_MAX.
  constexpr double kMinI64 = -9223372036854775808.0;
  constexpr double kMaxI64Excl = 9223372036854775808.0;

  const double c_first = centers[0];
  const double c_last = centers[n_bins - 1u];
  const double per_unit =
      (n_bins > 1u) ? static_cast<double>(n_bins - 1u) / (c_last - c_first) : 0.0;
  const bool use_guess = (n_bins > 1u) && std::isfinite(per_unit) && per_unit > 0.0;

  const auto crossover_group = [&](double b, double d) noexcept -> size_t {
    const auto pred = [&](size_t q) noexcept {
      return (centers[q] - b) > (d - centers[q]);
    };
    if (pred(0u)) {
      return 0u;
    }
    if (!pred(n_bins - 1u)) {
      return n_bins;
    }
    size_t lo = 0u;
    size_t hi = n_bins - 1u;
    if (use_guess) {
      const double mid = 0.5 * b + 0.5 * d;
      const double scaled = (mid - c_first) * per_unit;
      if (scaled >= 0.0 && scaled < static_cast<double>(n_bins - 1u)) {
        const size_t k = static_cast<size_t>(scaled) + 1u;
        if (pred(k)) {
          if (!pred(k - 1u)) {
            return k;
          }
          hi = k;
        } else {
          if (k + 1u < n_bins && pred(k + 1u)) {
            return k + 1u;
          }
          lo = k;
        }
      }
    }
    while (hi - lo > 1u) {
      const size_t mid_idx = lo + ((hi - lo) >> 1u);
      if (pred(mid_idx)) {
        hi = mid_idx;
      } else {
        lo = mid_idx;
      }
    }
    return hi;
  };

  std::vector<LandscapeCandidate> all_min_b(workers * stride_len, {kInf, -1});
  std::vector<LandscapeCandidate> all_max_d(workers * stride_len, {kInf, -1});

  parallel_blocks(
      count, workers,
      [&](unsigned worker, size_t begin, size_t end) {
        LandscapeCandidate *const min_b = all_min_b.data() + worker * stride_len;
        LandscapeCandidate *const max_d = all_max_d.data() + worker * stride_len;
        for (size_t r = begin; r < end; ++r) {
          if (((r - begin) & 0x3fffu) == 0u) {
            check_interrupt(interrupt);
          }
          const double dr = dims[static_cast<int64_t>(r) * dim_stride];
          if (!(dr >= kMinI64 && dr < kMaxI64Excl)) {
            continue;
          }
          if (static_cast<int64_t>(dr) != target_dim) {
            continue;
          }
          const double b = births[static_cast<int64_t>(r) * birth_stride];
          const double d = deaths[static_cast<int64_t>(r) * death_stride];
          if (!(std::abs(b) < inf_cutoff && std::abs(d) < inf_cutoff)) {
            continue;
          }
          if (!(b < d && b < c_last && d > c_first)) {
            continue;
          }
          const size_t g = crossover_group(b, d);
          const int64_t row = static_cast<int64_t>(r);
          if (g > 0u) {
            insert_top_k(min_b + g * cap, cap, b, row);
          }
          if (g < n_bins) {
            insert_top_k(max_d + g * cap, cap, -d, row);
          }
        }
      },
      interrupt);

  LandscapeCandidate *const base_b = all_min_b.data();
  LandscapeCandidate *const base_d = all_max_d.data();
  for (unsigned w = 1u; w < workers; ++w) {
    const LandscapeCandidate *const wb = all_min_b.data() + w * stride_len;
    const LandscapeCandidate *const wd = all_max_d.data() + w * stride_len;
    for (size_t g = 1u; g < groups; ++g) {
      for (size_t k = 0u; k < cap && wb[g * cap + k].row >= 0; ++k) {
        insert_top_k(base_b + g * cap, cap, wb[g * cap + k].key, wb[g * cap + k].row);
      }
    }
    for (size_t g = 0u; g + 1u < groups; ++g) {
      for (size_t k = 0u; k < cap && wd[g * cap + k].row >= 0; ++k) {
        insert_top_k(base_d + g * cap, cap, wd[g * cap + k].key, wd[g * cap + k].row);
      }
    }
  }

  std::vector<int64_t> rows;
  rows.reserve(2u * table_len);
  for (size_t g = 1u; g < groups; ++g) {
    for (size_t k = 0u; k < cap && base_b[g * cap + k].row >= 0; ++k) {
      rows.push_back(base_b[g * cap + k].row);
    }
  }
  for (size_t g = 0u; g + 1u < groups; ++g) {
    for (size_t k = 0u; k < cap && base_d[g * cap + k].row >= 0; ++k) {
      rows.push_back(base_d[g * cap + k].row);
    }
  }
  std::sort(rows.begin(), rows.end());
  rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
  return rows;
}
