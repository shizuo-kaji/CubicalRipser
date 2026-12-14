/* compute_pairs_modp.cpp

The coefficients of the column reduction (reduce_columns.h) in F_p, for a
prime p other than 2 (Config::modulus, below 2^31).  The reduction, its
working column, the order of the columns, the pivot table, the cache and the
emergent pairs are those over F_2; ComputePairs::compute_pairs_main picks
the field.  It is instantiated here, apart from compute_pairs.cpp, so that
the code compiled for F_2 stays as it is.  What F_p adds:

- Every entry carries its coefficient.  The coefficient of a (k+1)-cell t in
  the coboundary of its face s, that of s in the boundary of t, is (-1)^j
  when s is the face at the upper end of the axis t adds to s, and -(-1)^j at
  the lower end, j being the number of axes of s below that axis: the
  boundary of I_1 x ... x I_{k+1} with d[a, a+1] = [a+1] - [a].

- A column added to the working column is multiplied by the factor that
  cancels the pivot.  That needs the coefficient of the pivot in each reduced
  column, kept in pivot_coef.  A column that is not cached is added as its
  coboundary alone, as over F_2: the reduction then repeats, on the rows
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

#include <cstddef>
#include <cstdint>
#include <queue>
#include <vector>

#include "compute_pairs.h"
#include "cube.h"
#include "cubical_cells.h"
#include "dense_cubical_grids.h"
#include "reduce_columns.h"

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

private:
  uint32_t p_;
};

// A cell with its coefficient.
struct Term {
  Cube cube;
  uint32_t coef = 0;
};

struct TermLess {
  bool operator()(const Term &a, const Term &b) const {
    return CubeComparator()(a.cube, b.cube);
  }
};

// A heap of terms with the interface of CubeQue.
class TermQue : public std::priority_queue<Term, std::vector<Term>, TermLess> {
public:
  void reserve(size_t n) { this->c.reserve(n); }
  void clear() { this->c.clear(); }
  std::vector<Term> &container() { return this->c; }
};

// The sign of a k-cell in the boundary of a (k+1)-cell it is a face of (see
// the top of the file).
class FaceSigns {
public:
  FaceSigns() = default;
  FaceSigns(bool four_d, uint8_t dim) {
    const uint8_t up = static_cast<uint8_t>(dim + 1);
    for (uint8_t m = 0; m < cubical_cells::type_count(four_d, dim); ++m) {
      const uint8_t axes = cubical_cells::axes_of(four_d, dim, m);
      for (uint8_t n = 0; n < cubical_cells::type_count(four_d, up); ++n) {
        const uint8_t added = static_cast<uint8_t>(
            cubical_cells::axes_of(four_d, up, n) & ~axes);
        uint8_t a = 0;
        while (a < 4 && ((added >> a) & 1u) == 0u)
          ++a;
        uint8_t below = 0;
        for (uint8_t b = 0; b < a; ++b)
          below = static_cast<uint8_t>(below + ((axes >> b) & 1u));
        axis_[m][n] = a;
        odd_[m][n] = (below & 1u) != 0u;
      }
    }
  }

  // True when the coefficient of cell in the boundary of coface is -1.  The
  // cell is the lower face when the two share their coordinate on the added
  // axis; on a periodic axis, which has length 2 at least, the upper face of
  // a cell at the last coordinate has coordinate 0, not the cell's.
  bool negative(const Cube &cell, const Cube &coface) const {
    const uint8_t a = axis_[cell.m()][coface.m()];
    const uint32_t shift = 15u * a;
    const bool lower = ((cell.index >> shift) & 0x7fffULL) ==
                       ((coface.index >> shift) & 0x7fffULL);
    return lower != odd_[cell.m()][coface.m()];
  }

private:
  uint8_t axis_[cubical_cells::kMaxTypes][cubical_cells::kMaxTypes] = {};
  bool odd_[cubical_cells::kMaxTypes][cubical_cells::kMaxTypes] = {};
};

// Coefficients in F_p, as reduce_columns.h describes the interface.  It
// also keeps the factor of the column being added and the coefficient of
// the pivot of each reduced column.
class Fp {
public:
  typedef Term Entry;
  typedef TermQue Heap;
  struct Span {
    const Term *first;
    const Term *second;
    uint32_t factor;
  };
  typedef uint32_t Sum;

  static const Cube &cube(const Term &term) { return term.cube; }

  void set_up(const DenseCubicalGrids &dcg, uint8_t dim, size_t columns) {
    f = PrimeField(dcg.config->modulus);
    signs = FaceSigns(dcg.dim >= 4, dim);
    pivot_coef.assign(columns, 0);
  }
  void reset() { factor = 1; }
  Term term(const Cube &cell, const Cube &coface) const {
    return Term{coface, signs.negative(cell, coface) ? f.neg(factor) : factor};
  }
  bool combine(Term &term, const Term &other) const {
    term.coef = f.add(term.coef, other.coef);
    return term.coef != 0;
  }
  Sum accumulate(Sum sum, const Term &term) const { return f.add(sum, term.coef); }
  Sum accumulate(Sum sum, const Span &span) const {
    return f.add(sum, f.mul(span.first->coef, span.factor));
  }
  bool nonzero(Sum sum) const { return sum != 0; }
  Term entry(const Cube &cube, Sum sum) const { return Term{cube, sum}; }
  void push_span(std::vector<Span> &spans, const Term *begin,
                 const Term *end) const {
    spans.push_back(Span{begin, end, factor});
  }
  void append(std::vector<Term> &out, const Span &span) const {
    for (const Term *t = span.first; t != span.second; ++t)
      out.push_back(Term{t->cube, f.mul(t->coef, span.factor)});
  }
  void note_apparent_pivot(uint32_t i, const Cube &cell, const Cube &coface) {
    pivot_coef[i] = signs.negative(cell, coface) ? f.minus_one() : 1u;
  }
  void scale_to_cancel(const Term &pivot, uint32_t j) {
    factor = f.mul(f.neg(pivot.coef), f.inv(pivot_coef[j]));
  }
  void note_pivot(const Term &pivot, uint32_t i) { pivot_coef[i] = pivot.coef; }

private:
  PrimeField f;
  FaceSigns signs;
  uint32_t factor = 1; // of the column being added
  // The coefficient of the pivot of each reduced column (set once the
  // column has its pivot).
  std::vector<uint32_t> pivot_coef;
};

} // namespace

void ComputePairs::reduce_columns_modp(vector<Cube> &ctr, size_t ctl_size,
                                       uint64_t &num_apparent_pairs) {
  reduce_columns<LazyColumn<Fp>>(ctr, ctl_size, num_apparent_pairs);
}
