/* lazy_column.h

The heap working column of the cohomology reductions (LazyColumn), written
once for every coefficient field, and the fields: F2, and Fp for a prime p
other than 2 (Config::modulus, below 2^31).  ComputePairs::reduce_columns
(reduce_columns.h) and CriticalPairs (critical_pairs.cpp) reduce with it.

A field is a class of coefficients that LazyColumn derives from:

  Entry, Heap, Span, Sum  a cell with its coefficient, a heap of entries,
                          a column added and its factor, and a sum of
                          coefficients
  has_coefficients        false over F_2, where an entry is its cell alone
  cube(e), coef(e)        the cell of an entry, and its coefficient (1 over
                          F_2)
  term(cell, coface)      the entry of coface in the coboundary of cell,
                          times the factor of the column being added
  combine(e, f)           adds f to e, an entry of the same cell; false when
                          the sum is zero
  accumulate(s, e|span)   adds an entry, or the head of a column added times
                          its factor, to a sum
  nonzero(s), entry(c, s) whether a sum is nonzero, and the entry it makes
  push_span, append       store a column added, and copy what is left of it
                          times its factor
  set_up, reset           before the reduction, and before each column
  note_apparent_pivot, scale_to_cancel, note_pivot
                          record the coefficient of each pivot, and from it
                          the factor of the next column added
  set_factor, cancel_by_face
                          set that factor directly, or so that the
                          coboundary of a face of a cell cancels the cell

Over F_2 all of these are the identity, a constant or nothing, so the code
compiled for F_2 is that of a reduction over F_2 alone.

Everything here is in the unnamed namespace: each file that includes this
has its own copy, and a definition with external linkage (as ComputePairs::
reduce_columns) may name it only through a template argument.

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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <queue>
#include <utility>
#include <vector>

#include "compute_pairs.h"
#include "cube.h"
#include "cubical_cells.h"
#include "dense_cubical_grids.h"

namespace {

// Coefficients in F_2.  An entry of a column is its cube, and a sum of
// columns keeps the cubes that occur in it an odd number of times.  Nothing
// is recorded: every pivot has coefficient 1, and so has every column added.
struct F2 {
  typedef Cube Entry;
  typedef CubeQue Heap;
  typedef std::pair<const Cube *, const Cube *> Span;
  typedef unsigned Sum; // the number of occurrences
  static constexpr bool has_coefficients = false;

  static const Cube &cube(const Cube &entry) { return entry; }
  static uint32_t coef(const Cube &) { return 1u; }
  void set_up(const DenseCubicalGrids &, uint8_t, size_t) {}
  void reset() {}
  const Cube &term(const Cube &, const Cube &coface) const { return coface; }
  bool combine(Cube &, const Cube &) const { return false; }
  Sum accumulate(Sum sum, const Cube &) const { return sum + 1; }
  Sum accumulate(Sum sum, const Span &) const { return sum + 1; }
  bool nonzero(Sum sum) const { return (sum & 1U) != 0U; }
  const Cube &entry(const Cube &cube, Sum) const { return cube; }
  void push_span(std::vector<Span> &spans, const Cube *begin,
                 const Cube *end) const {
    spans.emplace_back(begin, end);
  }
  void append(std::vector<Cube> &out, const Span &span) const {
    out.insert(out.end(), span.first, span.second);
  }
  void note_apparent_pivot(uint32_t, const Cube &, const Cube &) {}
  void scale_to_cancel(const Cube &, uint32_t) {}
  void note_pivot(const Cube &, uint32_t) {}
  void set_factor(uint32_t) {}
  void cancel_by_face(const Cube &, const Cube &) {}
};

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

// The sign of a k-cell in the boundary of a (k+1)-cell it is a face of.  The
// boundary of I_1 x ... x I_{k+1}, with d[a, a+1] = [a+1] - [a], gives the
// face at the upper end of the axis the (k+1)-cell adds the coefficient
// (-1)^j, and the face at the lower end -(-1)^j, j being the number of axes
// of the k-cell below that axis.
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

// Coefficients in F_p.  It also keeps the factor of the column being added
// and, for ComputePairs, the coefficient of the pivot of each reduced column.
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
  static constexpr bool has_coefficients = true;

  static const Cube &cube(const Term &term) { return term.cube; }
  static uint32_t coef(const Term &term) { return term.coef; }

  // For the coboundaries of the cells of dimension dim, and `columns`
  // reduced columns.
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
  void set_factor(uint32_t c) { factor = c; }
  // The coefficient of row in the coboundary of face is +-1, its own inverse.
  void cancel_by_face(const Term &row, const Cube &face) {
    factor = signs.negative(face, row.cube) ? row.coef : f.neg(row.coef);
  }
  const PrimeField &arithmetic() const { return f; }

private:
  PrimeField f;
  FaceSigns signs;
  uint32_t factor = 1; // of the column being added
  // The coefficient of the pivot of each reduced column (set once the
  // column has its pivot).
  std::vector<uint32_t> pivot_coef;
};

// The heap working column.  A column added to it from storage (the cache of
// ComputePairs, a stored column of CriticalPairs) is not copied into the
// heap: it stays in place, sorted pivot first, and is read through a cursor,
// with a second heap ordering the cursors by the cube they point at.  Only
// freshly enumerated coboundaries go into the entry heap.  The pivot is held
// outside both heaps.
template <typename Field>
class LazyColumn : private Field {
  typedef typename Field::Entry Entry;
  typedef typename Field::Span Span;
  struct Cursor {
    Cube head;
    uint32_t span;
  };
  struct CursorLess {
    bool operator()(const Cursor &a, const Cursor &b) const {
      return CubeComparator()(a.head, b.head);
    }
  };

public:
  // A column sorted pivot first, as storage keeps it.
  typedef std::vector<Entry> Stored;

  using Field::note_apparent_pivot;
  using Field::set_factor;
  using Field::set_up;

  void reserve(size_t n) { fresh.reserve(n); }

  void clear() {
    fresh.clear();
    spans.clear();
    heads.clear();
    held = Entry();
    Field::reset();
  }

  // Add a cached column whose pivot is the held one, which it cancels.  Its
  // storage must stay in place until the column is cleared.
  void add_cached(const Stored &column) {
    held = Entry(); // column.front() cancels it
    if (column.size() > 1) {
      this->push_span(spans, column.data() + 1, column.data() + column.size());
      heads.push_back({Field::cube(column[1]),
                       static_cast<uint32_t>(spans.size() - 1)});
      std::push_heap(heads.begin(), heads.end(), CursorLess());
    }
  }

  // Add a stored column, sorted pivot first, times the factor; the held
  // pivot goes back.  Its storage must stay in place until the column is
  // cleared.
  void add_run(const Entry *begin, const Entry *end) {
    unpop();
    if (begin == end)
      return;
    this->push_span(spans, begin, end);
    heads.push_back({Field::cube(*begin), static_cast<uint32_t>(spans.size() - 1)});
    std::push_heap(heads.begin(), heads.end(), CursorLess());
  }

  // Add the coboundary of cell, whose cofaces are cubes; they may repeat.
  void add_fresh(const Cube &cell, const CachedColumn &cubes) {
    bool holding = Field::cube(held).index != NONE;
    for (const auto &cube : cubes) {
      if (holding && cube.index == Field::cube(held).index) {
        holding = false;
        Entry sum = held; // over F_p the two need not cancel
        if (this->combine(sum, this->term(cell, cube))) {
          fresh.push(sum);
        }
      } else {
        fresh.push(this->term(cell, cube));
      }
    }
    if (holding) {
      fresh.push(held);
    }
    held = Entry();
  }

  // The largest cube with a nonzero coefficient (over F_2, present an odd
  // number of times), which is then held; Cube() for the zero column.
  Cube pop_pivot() {
    const CubeComparator less;
    const CursorLess cursor_less;
    while (!fresh.empty() || !heads.empty()) {
      const Cube top =
          (heads.empty() || (!fresh.empty() &&
                             !less(Field::cube(fresh.top()), heads.front().head)))
              ? Field::cube(fresh.top())
              : heads.front().head;
      typename Field::Sum sum = 0;
      while (!fresh.empty() && Field::cube(fresh.top()).index == top.index) {
        sum = this->accumulate(sum, fresh.top());
        fresh.pop();
      }
      while (!heads.empty() && heads.front().head.index == top.index) {
        const uint32_t s = heads.front().span;
        std::pop_heap(heads.begin(), heads.end(), cursor_less);
        heads.pop_back();
        auto &span = spans[s];
        sum = this->accumulate(sum, span);
        if (++span.first != span.second) {
          heads.push_back({Field::cube(*span.first), s});
          std::push_heap(heads.begin(), heads.end(), cursor_less);
        }
      }
      if (this->nonzero(sum)) {
        held = this->entry(top, sum);
        return Field::cube(held);
      }
    }
    held = Entry();
    return Field::cube(held);
  }

  // The coefficient of the held pivot.
  uint32_t held_coef() const { return Field::coef(held); }

  // Puts the held pivot back.
  void unpop() {
    if (Field::cube(held).index != NONE) {
      fresh.push(held);
      held = Entry();
    }
  }

  // Forgets the held pivot.
  void drop() { held = Entry(); }

  // The held pivot is that of column j: the column added next is multiplied
  // so that it cancels it.
  void scale_to_cancel(uint32_t j) { Field::scale_to_cancel(held, j); }

  // The coboundary of face, a facet of the held pivot, is added next: it is
  // multiplied so that it cancels the pivot.
  void cancel_held_by(const Cube &face) { Field::cancel_by_face(held, face); }

  // The held pivot is new: it is that of column i.
  void note_pivot(uint32_t i) { Field::note_pivot(held, i); }

  // The column, sorted pivot first without repeats, as an exact-size vector.
  // The four arguments are scratch.
  Stored reduced(Stored &runs, Stored &runs_tmp, std::vector<size_t> &ends,
                 std::vector<size_t> &ends_tmp);

private:
  // Two columns sorted in CubeComparator-descending order, without repeats,
  // summed into out.
  void merge_descending(const Entry *a, const Entry *a_end, const Entry *b,
                        const Entry *b_end, Stored &out) const;

  typename Field::Heap fresh;
  // [cursor, end) of each column added from storage, with its factor over
  // F_p.
  std::vector<Span> spans;
  std::vector<Cursor> heads; // a heap under CursorLess
  Entry held;
};

template <typename Field>
void LazyColumn<Field>::merge_descending(const Entry *a, const Entry *a_end,
                                         const Entry *b, const Entry *b_end,
                                         Stored &out) const {
  const CubeComparator less;
  while (a != a_end && b != b_end) {
    if (Field::cube(*a).index == Field::cube(*b).index) {
      Entry sum = *a;
      if (this->combine(sum, *b)) {
        out.push_back(sum);
      }
      ++a;
      ++b;
    } else if (less(Field::cube(*b), Field::cube(*a))) {
      out.push_back(*a++);
    } else {
      out.push_back(*b++);
    }
  }
  out.insert(out.end(), a, a_end);
  out.insert(out.end(), b, b_end);
}

template <typename Field>
typename LazyColumn<Field>::Stored
LazyColumn<Field>::reduced(Stored &runs, Stored &runs_tmp,
                           std::vector<size_t> &ends,
                           std::vector<size_t> &ends_tmp) {
  // The held pivot and the fresh entries left, sorted and with equal cells
  // summed, make the first run; what is left of each column added from
  // storage is another.  The runs are summed pairwise until one is left.
  std::vector<Entry> &items = fresh.container();
  const CubeComparator less;
  std::sort(items.begin(), items.end(), [&less](const Entry &a, const Entry &b) {
    return less(Field::cube(b), Field::cube(a));
  });
  runs.clear();
  ends.clear();
  if (Field::cube(held).index != NONE) {
    runs.push_back(held);
  }
  for (size_t k = 0; k < items.size();) {
    if (k + 1 < items.size() &&
        Field::cube(items[k]).index == Field::cube(items[k + 1]).index) {
      // A nonzero sum goes on to meet the next entry of the same cell.
      k += this->combine(items[k + 1], items[k]) ? 1U : 2U;
    } else {
      runs.push_back(items[k++]);
    }
  }
  items.clear();
  ends.push_back(runs.size());
  for (const auto &span : spans) {
    if (span.first != span.second) {
      this->append(runs, span);
      ends.push_back(runs.size());
    }
  }
  while (ends.size() > 1) {
    runs_tmp.clear();
    ends_tmp.clear();
    size_t start = 0;
    size_t r = 0;
    for (; r + 1 < ends.size(); r += 2) {
      merge_descending(runs.data() + start, runs.data() + ends[r],
                       runs.data() + ends[r], runs.data() + ends[r + 1],
                       runs_tmp);
      ends_tmp.push_back(runs_tmp.size());
      start = ends[r + 1];
    }
    if (r < ends.size()) {
      runs_tmp.insert(runs_tmp.end(), runs.begin() + start,
                      runs.begin() + ends[r]);
      ends_tmp.push_back(runs_tmp.size());
    }
    runs.swap(runs_tmp);
    ends.swap(ends_tmp);
  }
  Stored column(runs.begin(), runs.end());
  // Do not keep the scratch of an exceptionally long column.
  if (runs.capacity() > (1U << 16) || runs_tmp.capacity() > (1U << 16)) {
    Stored().swap(runs);
    Stored().swap(runs_tmp);
  }
  return column;
}

} // namespace
