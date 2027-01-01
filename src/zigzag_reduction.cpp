/* SPDX-License-Identifier: LGPL-3.0-or-later
 * This file is part of CubicalRipser.
 * See LICENSE and COPYING in the project root for full license terms.
 */
/* Persistence of the FastZigzag coned filtration over run cells. */

#include "zigzag_reduction.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "prime_field.h"
#include "union_find.h"

namespace {

constexpr uint32_t kNone = std::numeric_limits<uint32_t>::max();

// The reduction is written once for every coefficient field.  A field is a
// class of coefficients, with the names lazy_column.h uses:
//
//   Entry                 a cell (its rank) with its coefficient
//   Sum, Factor           a sum of coefficients, and what a column is
//                         multiplied by when it is added
//   has_coefficients      false over F_2, where an entry is its cell alone
//   cell(e)               the cell of an entry
//   term(cell, negative)  the entry of a cell with coefficient 1 or -1
//   accumulate(s, e)      adds an entry to a sum
//   nonzero(s), entry(cell, s)
//                         whether a sum is nonzero, and the entry it makes
//   factor(e, pivot)      what a column with this pivot is multiplied by to
//                         cancel e, an entry of the same cell
//   times(e, factor)      an entry times a factor
//
// Entries are ordered by cell.  Over F_2 all of these are the identity, a
// constant or nothing, so the code compiled for F_2 is that of a reduction
// over F_2 alone.

// Coefficients in F_2.  An entry of a column is its cell, and a sum of
// columns keeps the cells that occur in it an odd number of times.
struct F2 {
  typedef uint32_t Entry;
  typedef unsigned Sum; // the number of occurrences
  struct Factor {};
  static constexpr bool has_coefficients = false;

  explicit F2(uint32_t) {}
  static uint32_t cell(Entry entry) { return entry; }
  Entry term(uint32_t cell, bool) const { return cell; }
  Sum accumulate(Sum sum, Entry) const { return sum + 1; }
  bool nonzero(Sum sum) const { return (sum & 1U) != 0U; }
  Entry entry(uint32_t cell, Sum) const { return cell; }
  Factor factor(Entry, Entry) const { return {}; }
  Entry times(Entry entry, Factor) const { return entry; }
};

// Coefficients in F_p for a prime p other than 2.  An entry is its cell in
// the high half and its coefficient, in [1, p), in the low half.
class Fp {
public:
  typedef uint64_t Entry;
  typedef uint32_t Sum;
  typedef uint32_t Factor;
  static constexpr bool has_coefficients = true;

  explicit Fp(uint32_t p) : f(p) {}
  static uint32_t cell(Entry entry) {
    return static_cast<uint32_t>(entry >> 32);
  }
  Entry term(uint32_t cell, bool negative) const {
    return entry(cell, negative ? f.minus_one() : 1U);
  }
  Sum accumulate(Sum sum, Entry entry) const { return f.add(sum, coef(entry)); }
  bool nonzero(Sum sum) const { return sum != 0; }
  Entry entry(uint32_t cell, Sum sum) const {
    return static_cast<uint64_t>(cell) << 32 | sum;
  }
  Factor factor(Entry entry, Entry pivot) const {
    return f.mul(f.neg(coef(entry)), f.inv(coef(pivot)));
  }
  Entry times(Entry entry, Factor factor) const {
    return this->entry(cell(entry), f.mul(coef(entry), factor));
  }

private:
  PrimeField f;

  static uint32_t coef(Entry entry) { return static_cast<uint32_t>(entry); }
};

// The faces of a cell come in pairs along each of its axes, the lower one
// first (for_each_face_run).  With d[a, a+1] = [a+1] - [a], the boundary of
// I_1 x ... x I_k gives the upper face along its j-th axis (from 0) the
// coefficient (-1)^j and the lower one -(-1)^j.  True when the i-th face has
// coefficient -1.
inline bool face_is_negative(unsigned i) { return (((i >> 1) ^ i) & 1U) == 0U; }

// Working column as a max-heap with lazy cancellation.  Adding a column
// only pushes its entries, so a long working column (a cycle being pushed
// down past many cells) is not copied on every addition.
template <class Field> class WorkingColumn : private Field {
  typedef typename Field::Entry Entry;

public:
  explicit WorkingColumn(const Field &field) : Field(field) {}

  void clear() { heap_.clear(); }

  void add(const std::vector<Entry> &column) {
    for (Entry entry : column) {
      heap_.push_back(entry);
      std::push_heap(heap_.begin(), heap_.end());
    }
  }

  // Adds a column times a factor.
  void add(const std::vector<Entry> &column, typename Field::Factor factor) {
    for (Entry entry : column) {
      heap_.push_back(this->times(entry, factor));
      std::push_heap(heap_.begin(), heap_.end());
    }
  }

  // The largest cell with a nonzero coefficient (over F_2, with odd
  // multiplicity) as one entry, the pivot; its cell is kNone if the column is
  // zero.  Cancelled entries above it are discarded.
  Entry pivot() {
    while (!heap_.empty()) {
      const Entry first = heap_.front();
      const uint32_t cell = Field::cell(first);
      // Every entry between the top of a heap and an entry of the same cell
      // is of that cell, so the top is alone unless one of the two below it
      // shares its cell.
      const size_t size = heap_.size();
      if ((size < 2 || Field::cell(heap_[1]) != cell) &&
          (size < 3 || Field::cell(heap_[2]) != cell))
        return first;
      typename Field::Sum sum = 0;
      do {
        sum = this->accumulate(sum, pop());
      } while (!heap_.empty() && Field::cell(heap_.front()) == cell);
      if (this->nonzero(sum)) {
        const Entry top = this->entry(cell, sum);
        heap_.push_back(top);
        std::push_heap(heap_.begin(), heap_.end());
        return top;
      }
    }
    return this->entry(kNone, 0);
  }

  // Removes the entry just returned by pivot().
  void remove_pivot() { pop(); }

  // The reduced column in increasing order; leaves the working column empty.
  void drain(std::vector<Entry> &out) {
    out.clear();
    for (Entry entry = pivot(); Field::cell(entry) != kNone; entry = pivot()) {
      remove_pivot();
      out.push_back(entry);
    }
    std::reverse(out.begin(), out.end());
  }

private:
  std::vector<Entry> heap_;

  Entry pop() {
    std::pop_heap(heap_.begin(), heap_.end());
    const Entry top = heap_.back();
    heap_.pop_back();
    return top;
  }
};

// Spanning forest of the graph L formed by vertex and edge runs, grown in the
// order their cones enter the coned filtration.  Vertices are numbered as they
// are added, so a lower number means an older vertex.  Components are tracked
// by union-find whose roots are their oldest vertices; the trees are kept as
// parent pointers, so the path between two vertices of one tree is read off
// in time proportional to its length.
class ConeForest {
public:
  explicit ConeForest(size_t runs) : index_(runs, kNone) {}

  void add_vertex(uint32_t run) {
    const uint32_t v = static_cast<uint32_t>(vertex_run_.size());
    index_[run] = v;
    vertex_run_.push_back(run);
    component_.push_back(v);
    size_.push_back(1);
    tree_parent_.push_back(v);
    tree_edge_.push_back(kNone);
    seen_.push_back(0);
  }

  // Adds the edge run e between vertex runs a and b.  Returns the oldest
  // vertex run of the younger component if e joins two components, and kNone
  // otherwise.
  uint32_t join(uint32_t a, uint32_t b, uint32_t e) {
    const uint32_t u = index_[a];
    const uint32_t w = index_[b];
    const uint32_t ru = uf_find(component_, u);
    const uint32_t rw = uf_find(component_, w);
    if (ru == rw)
      return kNone;
    // Re-rooting the smaller tree keeps the total work O(n log n).
    if (size_[ru] < size_[rw])
      attach(u, w, e);
    else
      attach(w, u, e);
    const uint32_t older = std::min(ru, rw);
    const uint32_t younger = std::max(ru, rw);
    size_[older] = size_[ru] + size_[rw];
    component_[younger] = older;
    return vertex_run_[younger];
  }

  // The tree path from vertex run b to vertex run a, which share a tree:
  // calls emit(e, from, to) for each of its edge runs e, with the vertices,
  // by number, that the path goes through it from and to.
  template <class Emit> void path(uint32_t a, uint32_t b, Emit &&emit) {
    const uint32_t u = index_[a];
    const uint32_t w = index_[b];
    // Climb from both ends in turn, marking visited vertices; the first
    // vertex reached by both is the lowest common ancestor.
    ++epoch_;
    const uint32_t mark_u = epoch_ << 1;
    const uint32_t mark_w = mark_u | 1U;
    uint32_t x = u;
    uint32_t y = w;
    seen_[x] = mark_u;
    seen_[y] = mark_w;
    uint32_t ancestor = kNone;
    while (ancestor == kNone) {
      if (tree_parent_[x] != x) {
        x = tree_parent_[x];
        if (seen_[x] == mark_w)
          ancestor = x;
        seen_[x] = mark_u;
      }
      if (ancestor == kNone && tree_parent_[y] != y) {
        y = tree_parent_[y];
        if (seen_[y] == mark_u)
          ancestor = y;
        seen_[y] = mark_w;
      }
    }
    for (uint32_t v = u; v != ancestor; v = tree_parent_[v])
      emit(tree_edge_[v], tree_parent_[v], v);
    for (uint32_t v = w; v != ancestor; v = tree_parent_[v])
      emit(tree_edge_[v], v, tree_parent_[v]);
  }

  // The vertex run with this number.
  uint32_t run_of(uint32_t vertex) const { return vertex_run_[vertex]; }

private:
  std::vector<uint32_t> index_;      // run id -> vertex number
  std::vector<uint32_t> vertex_run_; // vertex number -> run id
  std::vector<uint32_t> component_;  // union-find parent
  std::vector<uint32_t> size_;       // component size, valid at roots
  std::vector<uint32_t> tree_parent_;
  std::vector<uint32_t> tree_edge_;  // edge run to tree_parent_
  std::vector<uint32_t> seen_;       // path search marks
  uint32_t epoch_{0};

  // Re-roots the tree of x at x and hangs it below y through edge e.
  void attach(uint32_t x, uint32_t y, uint32_t e) {
    uint32_t parent = y;
    uint32_t edge = e;
    while (true) {
      const uint32_t next = tree_parent_[x];
      const uint32_t next_edge = tree_edge_[x];
      tree_parent_[x] = parent;
      tree_edge_[x] = edge;
      if (next == x)
        break;
      parent = x;
      edge = next_edge;
      x = next;
    }
  }
};

class ConedReducer {
public:
  ConedReducer(const ZigzagRunTable &table, bool exhaustive, uint32_t modulus,
               cubicalripser::Interrupt *interrupt)
      : table_(table), grid_(table.grid), exhaustive_(exhaustive),
        modulus_(modulus), interrupt_(interrupt), n_(static_cast<uint32_t>(table.runs.size())),
        birth_column_(2 * static_cast<size_t>(n_) + 1, kNone) {}

  std::vector<ConedPair> run(int max_dim) {
    // H_0 comes first: it identifies the negative (spanning-tree) edges, which
    // the dimension-2 reduction leaves out.
    pair_components();
    // Pairs of dimension p are found by reducing the (p + 1)-cells.  Going
    // down from the top lets every birth found in one dimension skip its own
    // column in the next (clearing).  Without it those columns are reduced to
    // zero, which costs far more than the reduction above that finds them:
    // the dimensions above max_dim + 1 are reduced too, only for clearing.
    // (H_0 alone, max_dim = 0, needs no reduction.)
    const int top = max_dim >= 1 ? grid_.dim + 1 : 1;
    for (int dim = top; dim >= 2; --dim) {
      const bool record = dim <= max_dim + 1;
      if (modulus_ != 2 && depends_on_field(dim))
        pair_boundaries<Fp>(static_cast<uint8_t>(dim), dim == top, record);
      else
        pair_boundaries<F2>(static_cast<uint8_t>(dim), dim == top, record);
    }
    return std::move(pairs_);
  }

private:
  const ZigzagRunTable &table_;
  const ZigzagCellGrid &grid_;
  const bool exhaustive_;
  const uint32_t modulus_; // the prime p of the coefficients F_p
  cubicalripser::Interrupt *const interrupt_;
  const uint32_t n_;
  // birth_column_[q]: the column whose pivot is cell q, i.e. q is the birth of
  // a pair; kNone otherwise.
  std::vector<uint32_t> birth_column_;
  std::vector<ConedPair> pairs_;
  // Base edge runs that merge two components in H_0, by run id.
  std::vector<bool> negative_edge_;

  uint32_t base_rank(uint32_t run) const { return run + 1; }
  uint32_t cone_rank(uint32_t run) const {
    return 2 * n_ - table_.runs[run].deletion;
  }
  uint32_t cone_run(uint32_t rank) const {
    return table_.deletion_order[2 * n_ - rank];
  }
  uint8_t run_dim(uint32_t run) const {
    return grid_.cell_dim(table_.runs[run].cell);
  }

  // Whether the pairs found by reducing the dim-cells can depend on the
  // field.  They give the zigzag intervals of dimension dim - 1 and dim - 2
  // (see compute_zigzag).  Those of dimension 0 are the same over every
  // field, and so are those of dimension d - 1 for d spatial axes: by
  // Alexander duality they are the intervals of the reduced H_0 of the
  // complements (their components apart from the unbounded one).  That leaves
  // dimension 1 for three spatial axes; everything else is reduced over F_2
  // for every p.
  bool depends_on_field(int dim) const { return grid_.dim == 3 && dim <= 3; }

  // Boundary as increasing ranks: d(w·r) = r - w·(dr), with d(w·v) = v - w.
  template <class Field>
  void boundary(uint32_t rank, std::vector<typename Field::Entry> &out,
                const Field &field) const {
    out.clear();
    unsigned i = 0; // counts the faces
    if (rank > n_) {
      const uint32_t run = cone_run(rank);
      out.push_back(field.term(base_rank(run), false));
      if (run_dim(run) == 0)
        out.push_back(field.term(0, true));
      else
        table_.for_each_face_run(run, [&](uint32_t q) {
          out.push_back(field.term(cone_rank(q), !face_is_negative(i++)));
        });
    } else {
      table_.for_each_face_run(rank - 1, [&](uint32_t q) {
        out.push_back(field.term(base_rank(q), face_is_negative(i++)));
      });
    }
    std::sort(out.begin(), out.end());
  }

  // Reduction state of one dimension, over one field.
  template <class Field> struct Reduction {
    explicit Reduction(uint32_t modulus) : field(modulus), working(field) {}

    Field field;
    uint8_t dim;
    bool top;
    // The pairs are returned; otherwise they only clear the next dimension.
    bool record;
    // Columns hold only positive edges (dimension 2; see pair_boundaries).
    bool positive_edges_only;
    // Cached columns are reduced exhaustively (see pair_boundaries).
    bool exhaustive;
    // Reduced columns that differ from the boundary of their cell.
    std::unordered_map<uint32_t, std::vector<typename Field::Entry>> reduced;
    std::vector<typename Field::Entry> column;
    WorkingColumn<Field> working;
  };

  template <class Field>
  void drop_negative_edges(std::vector<typename Field::Entry> &column) const {
    column.erase(std::remove_if(column.begin(), column.end(),
                                [this](typename Field::Entry entry) {
                                  const uint32_t rank = Field::cell(entry);
                                  return rank <= n_ &&
                                         negative_edge_[rank - 1];
                                }),
                 column.end());
  }

  // Adds the reduced column of `owner`, whose pivot is the cell of `entry`,
  // to the working column, times the factor that cancels `entry` there.
  template <class Field>
  void add_column_of(uint32_t owner, typename Field::Entry entry,
                     Reduction<Field> &red) {
    const auto cached = red.reduced.find(owner);
    if (cached != red.reduced.end()) {
      red.working.add(cached->second,
                      red.field.factor(entry, cached->second.back()));
      return;
    }
    boundary(owner, red.column, red.field);
    if (red.positive_edges_only)
      drop_negative_edges<Field>(red.column);
    red.working.add(red.column, red.field.factor(entry, red.column.back()));
  }

  // Reduces the column of `cell` already loaded into red.working and records
  // its pair.  `cache` keeps the reduced column even if no column was added.
  template <class Field>
  void reduce(uint32_t cell, bool cache, Reduction<Field> &red) {
    for (auto entry = red.working.pivot(); Field::cell(entry) != kNone;
         entry = red.working.pivot()) {
      const uint32_t pivot = Field::cell(entry);
      const uint32_t other = birth_column_[pivot];
      if (other == kNone) {
        birth_column_[pivot] = cell;
        if (red.record)
          pairs_.push_back({static_cast<uint8_t>(red.dim - 1), pivot, cell});
        if (cache)
          store_reduced(cell, red);
        return;
      }
      add_column_of(other, entry, red);
      cache = true;
    }
    // A zero column creates a dim-cycle.  Below the top dimension such a cell
    // has already been cleared, because the coned complex is contractible.
    if (!red.top)
      throw std::logic_error("zigzag: unexpected essential class");
  }

  // Moves the working column, whose pivot has just been paired, into the
  // cache.  With exhaustive reduction, every entry below the pivot that is the
  // pivot of another column is eliminated first, so cached columns stay short.
  template <class Field>
  void store_reduced(uint32_t cell, Reduction<Field> &red) {
    std::vector<typename Field::Entry> &stored = red.reduced[cell];
    if (!red.exhaustive) {
      red.working.drain(stored);
      return;
    }
    stored.assign(1, red.working.pivot());
    red.working.remove_pivot();
    for (auto entry = red.working.pivot(); Field::cell(entry) != kNone;
         entry = red.working.pivot()) {
      const uint32_t other = birth_column_[Field::cell(entry)];
      if (other == kNone) {
        red.working.remove_pivot();
        stored.push_back(entry);
      } else {
        add_column_of(other, entry, red); // cancels entry
      }
    }
    std::reverse(stored.begin(), stored.end());
  }

  template <class Field>
  void reduce_boundary(uint32_t cell, Reduction<Field> &red) {
    boundary(cell, red.column, red.field);
    if (red.positive_edges_only)
      drop_negative_edges<Field>(red.column);
    red.working.clear();
    red.working.add(red.column);
    reduce(cell, false, red);
  }

  // Pairs of dimension dim - 1 by reducing the boundaries of the dim-cells in
  // increasing rank.  Cells already found as births are positive and skipped.
  //
  // In dimension 2 every column is a 1-cycle of base edges (see
  // pair_cone_triangles), whose newest edge -- its pivot -- is positive.
  // Restricting the columns to positive edges is linear and keeps all
  // pivots, so the negative edges are dropped.  For two-dimensional frames,
  // where cached columns of noisy sequences are added again and again, they
  // are also reduced exhaustively unless disabled.  In measurements this cut
  // the time on noisy 2D sequences by up to a third and cost about 15% on
  // smooth ones; it slowed down three-dimensional frames, and enabling it only
  // once reuse becomes frequent was slower than either fixed choice.
  template <class Field>
  void pair_boundaries(uint8_t dim, bool top, bool record) {
    Reduction<Field> red(modulus_);
    red.dim = dim;
    red.top = top;
    red.record = record;
    red.positive_edges_only = dim == 2;
    red.exhaustive = exhaustive_ && dim == 2 && grid_.dim == 2;
    for (uint32_t run = 0; run < n_; ++run) {
      if (run % 256 == 0)
        cubicalripser::check_interrupt(interrupt_);
      const uint32_t cell = base_rank(run);
      if (run_dim(run) == dim && birth_column_[cell] == kNone)
        reduce_boundary(cell, red);
    }
    if (dim == 2) {
      pair_cone_triangles(red);
      return;
    }
    for (uint32_t k = n_; k-- > 0;) { // cones, rank 2n - k
      if (k % 256 == 0)
        cubicalripser::check_interrupt(interrupt_);
      const uint32_t cell = 2 * n_ - k;
      if (run_dim(table_.deletion_order[k]) + 1 == dim &&
          birth_column_[cell] == kNone)
        reduce_boundary(cell, red);
    }
  }

  // The cone triangles w·e (dimension 2) without column reduction of their
  // cone parts.  Cone cells enter in reverse deletion order and form the
  // coned subcomplex w·L; its cone edges and triangles behave like the
  // vertices and edges of the graph L.  A triangle joining two components of
  // L therefore kills the cone edge of the younger component's oldest vertex
  // (elder rule).  For a triangle w·e inside one component, adding the
  // triangles along the path between the ends of e in a spanning forest of L
  // cancels the cone part, leaving the cycle e + path in K, which is reduced
  // against the base columns as usual.  With signs, the path runs from the
  // upper end of e to its lower end, and an edge it goes through from its
  // upper end to its lower end has coefficient -1.
  template <class Field> void pair_cone_triangles(Reduction<Field> &red) {
    ConeForest forest(n_);
    for (uint32_t k = n_; k-- > 0;) { // increasing rank 2n - k
      if (k % 256 == 0)
        cubicalripser::check_interrupt(interrupt_);
      const uint32_t run = table_.deletion_order[k];
      const uint32_t cell = 2 * n_ - k;
      if (run_dim(run) == 0) {
        forest.add_vertex(run);
        continue;
      }
      if (run_dim(run) != 1)
        continue;
      uint32_t ends[2];
      int i = 0;
      table_.for_each_face_run(run, [&](uint32_t q) { ends[i++] = q; });
      const uint32_t younger = forest.join(ends[0], ends[1], run);
      const bool cleared = birth_column_[cell] != kNone;
      if (younger != kNone) {
        if (cleared) // a positive triangle lies inside one component
          throw std::logic_error("zigzag: positive cone triangle joins L");
        birth_column_[cone_rank(younger)] = cell;
        pairs_.push_back({1, cone_rank(younger), cell});
        continue;
      }
      if (cleared)
        continue;
      red.column.clear();
      forest.path(ends[0], ends[1],
                  [&](uint32_t edge, uint32_t from, uint32_t to) {
                    bool negative = false;
                    // The lower end of an edge is its vertex with the lower
                    // cell id.
                    if constexpr (Field::has_coefficients)
                      negative = table_.runs[forest.run_of(from)].cell >
                                 table_.runs[forest.run_of(to)].cell;
                    red.column.push_back(
                        red.field.term(base_rank(edge), negative));
                  });
      red.column.push_back(red.field.term(base_rank(run), false));
      drop_negative_edges<Field>(red.column);
      red.working.clear();
      red.working.add(red.column);
      // The column is not the boundary of its cell, so it is always kept.
      reduce(cell, true, red);
    }
  }

  // H_0 by union-find over the cone vertex (rank 0), the vertex runs, the edge
  // runs and the cone edges w·v, in increasing rank.
  void pair_components() {
    negative_edge_.assign(n_, false);
    std::vector<uint32_t> parent(static_cast<size_t>(n_) + 1);
    std::iota(parent.begin(), parent.end(), 0U);
    auto join = [&](uint32_t a, uint32_t b, uint32_t edge) {
      const uint32_t ra = uf_find(parent, a);
      const uint32_t rb = uf_find(parent, b);
      if (ra == rb)
        return false; // the edge creates a 1-cycle
      // Roots are the oldest (lowest-rank) vertices of their components, so
      // the younger root dies.
      const uint32_t younger = std::max(ra, rb);
      parent[younger] = std::min(ra, rb);
      pairs_.push_back({0, younger, edge});
      return true;
    };

    for (uint32_t r = 0; r < n_; ++r) {
      if (run_dim(r) != 1)
        continue;
      uint32_t ends[2];
      int i = 0;
      table_.for_each_face_run(r, [&](uint32_t q) { ends[i++] = q; });
      if (join(base_rank(ends[0]), base_rank(ends[1]), base_rank(r)))
        negative_edge_[r] = true;
    }
    // Cone edges enter in reverse deletion order.
    for (uint32_t k = n_; k-- > 0;) {
      const uint32_t r = table_.deletion_order[k];
      if (run_dim(r) == 0)
        join(0, base_rank(r), cone_rank(r));
    }
  }
};

} // namespace

std::vector<ConedPair> reduce_coned_filtration(const ZigzagRunTable &table,
                                               int max_dim, bool exhaustive,
                                               uint32_t modulus,
                                               cubicalripser::Interrupt *interrupt) {
  return ConedReducer(table, exhaustive, modulus, interrupt).run(max_dim);
}
