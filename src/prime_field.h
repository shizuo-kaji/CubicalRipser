// SPDX-License-Identifier: LGPL-3.0-or-later
/* prime_field.h

Arithmetic in F_p, shared by the reductions over F_p: the cohomology
reductions (lazy_column.h) and zigzag persistence (zigzag_reduction.cpp).

It is in the unnamed namespace, as lazy_column.h is: each file that includes
this has its own copy.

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

namespace {

// Arithmetic in F_p for a prime p below 2^31, on representatives in [0, p).
class PrimeField {
public:
  explicit PrimeField(uint32_t p = 2) : p_(p) {}

  uint32_t add(uint32_t a, uint32_t b) const {
    const uint64_t s = static_cast<uint64_t>(a) + b;
    return static_cast<uint32_t>(s >= p_ ? s - p_ : s);
  }
  uint32_t mul(uint32_t a, uint32_t b) const {
    return static_cast<uint32_t>(static_cast<uint64_t>(a) * b % p_);
  }
  uint32_t neg(uint32_t a) const { return a == 0 ? 0 : p_ - a; }
  // The inverse of a nonzero a, by the extended Euclidean algorithm.
  uint32_t inv(uint32_t a) const {
    if (a <= 1u || a == p_ - 1u)
      return a;
    int64_t r0 = p_, r1 = a, s0 = 0, s1 = 1;
    while (r1 != 0) {
      const int64_t q = r0 / r1;
      const int64_t r2 = r0 - q * r1;
      r0 = r1;
      r1 = r2;
      const int64_t s2 = s0 - q * s1;
      s0 = s1;
      s1 = s2;
    }
    return static_cast<uint32_t>(s0 < 0 ? s0 + p_ : s0);
  }
  uint32_t minus_one() const { return p_ - 1; }
  uint32_t modulus() const { return p_; }

private:
  uint32_t p_;
};

// Multiplies values in [0, p) by a fixed factor in [0, p), for p < 2^31,
// without division in the inner loop (Shoup's precomputed quotient).
class PrimeMultiplier {
public:
  PrimeMultiplier(uint32_t factor, uint32_t p)
      : w_(factor), p_(p),
        wp_((static_cast<uint64_t>(factor) << 32) / p) {}

  uint32_t operator()(uint32_t a) const {
    const uint64_t q = (wp_ * a) >> 32;
    const uint64_t r = static_cast<uint64_t>(a) * w_ - q * p_;
    return static_cast<uint32_t>(r >= p_ ? r - p_ : r);
  }

private:
  uint32_t w_;
  uint32_t p_;
  uint64_t wp_;
};

} // namespace
