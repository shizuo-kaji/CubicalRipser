# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""Select optimal Wasserstein matches between two diagrams."""

import math

import numpy as np
import ot
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist


def _component_matching(costs):
    """Return an optimal matching. The last row and column hold the diagonal costs."""
    n, m = costs.shape[0] - 1, costs.shape[1] - 1
    if n and m:
        first_row = costs[0, :m] < costs[0, m] + costs[n, :m]
        first_col = costs[:n, 0] < costs[:n, m] + costs[n, 0]
        if first_row.all() and first_col.all():
            square = np.zeros((n + m, n + m))
            square[:n, :m] = costs[:n, :m]
            square[:n, m:] = costs[:n, m:]
            square[n:, :m] = costs[n:, :m]
            r, c = linear_sum_assignment(square)
            real = (r < n) & (c < m)
            return r[real], c[real]
    # Points can match only where this is cheaper than sending both to the
    # diagonal. Solving the components of these pairs separately keeps the
    # rounding of long intervals away from short ones.
    rows, cols = np.nonzero(costs[:n, :m] < costs[:n, m:] + costs[n:, :m])
    pairs = coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols + n)), shape=(n + m, n + m))
    labels = connected_components(pairs, directed=False)[1]
    order = np.argsort(labels, kind="stable")
    ix, iy = [], []
    for group in np.split(order, np.flatnonzero(np.diff(labels[order])) + 1):
        k = np.searchsorted(group, n)
        i, j = group[:k], group[k:] - n
        if not (len(i) and len(j)):
            continue
        # One diagonal copy per point keeps every cost as it is. Subtracting
        # the diagonal costs instead would round away small point costs.
        square = np.zeros((len(group), len(group)))
        square[:k, :len(j)] = costs[np.ix_(i, j)]
        square[:k, len(j):] = costs[i, m:]
        square[k:, :len(j)] = costs[n, j]
        r, c = linear_sum_assignment(square)
        real = (r < k) & (c < len(j))
        ix.append(i[r[real]])
        iy.append(j[c[real]])
    empty = [np.empty(0, dtype=np.intp)]
    return np.concatenate(ix + empty), np.concatenate(iy + empty)


def _with_diagonal(ix, iy, n, m):
    """Complete a matching with the points that go to the diagonal."""
    rows = np.r_[ix, np.setdiff1d(np.arange(n), ix), np.full(m - len(iy), n)]
    cols = np.r_[iy, np.full(n - len(ix), m), np.setdiff1d(np.arange(m), iy)]
    return rows, cols, np.ones(len(rows))


def transport_plan(costs, num_iter_max):
    """Return the rows, columns and masses of an optimal plan.

    ``costs`` is a finite (n + 1, m + 1) array whose last row and column stand
    for the diagonal, with cost zero in the corner.
    """
    n, m = costs.shape[0] - 1, costs.shape[1] - 1
    supply, demand = np.r_[np.ones(n), m], np.r_[np.ones(m), n]
    # Sending both points to the diagonal costs at most half of this limit, so no
    # optimal plan uses a larger cost. The solver's tolerance grows with the
    # largest cost, which can be much larger for intervals that are far apart.
    limit = 2.0 * (float(costs[:n, m].max()) + float(costs[n, :m].max()))
    if limit == 0:
        none = np.empty(0, dtype=np.intp)
        return _with_diagonal(none, none, n, m)
    scaled = np.minimum(costs, limit, dtype=np.float64)
    # The solver adds 1 to the largest cost. A power of two makes this negligible.
    largest = float(scaled.max())
    factor = 2.0 ** min(20 - math.frexp(largest)[1], 1000)
    scaled *= factor
    largest *= factor
    plan, log = ot.emd(supply, demand, scaled, numItermax=num_iter_max, log=True)
    rows, cols = np.nonzero(plan > 0)
    mass = plan[rows, cols]
    total = mass @ scaled[rows, cols]
    # Pivots stop at about 1e-15 of potentials as large as (n + m) times the
    # largest cost. Only n + m times this can be missing from the total.
    if total and log["warning"] is None and 1e-14 * (n + m) ** 2 * (largest + 1) > 1e-6 * total:
        # Potentials with u[i] + v[j] <= cost[i, j] bound the optimal total from
        # below. Allow for rounding, since large potentials can cancel.
        u = log["u"]
        v = np.subtract(scaled, u[:, None], out=plan).min(axis=0)
        del plan
        gap = total - (u @ supply + v @ demand)
        gap += 1e-15 * (np.abs(u) @ supply + np.abs(v) @ demand)
        if gap > 1e-6 * total:
            return _with_diagonal(*_component_matching(scaled), n, m)
    return rows, cols, mass


def _scaled_matching(x, y, p, q, num_iter_max):
    # A common binary shift is exact. Keep the smallest possible coordinate
    # difference (one input ulp) and its powers in the normal float64 range.
    magnitudes = np.abs(np.concatenate((x, y))).ravel()
    nonzero = magnitudes[magnitudes != 0]
    if not nonzero.size:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)
    lo, hi = np.frexp([nonzero.min(), nonzero.max()])[1]
    span = int(hi - lo)
    largest_power = max(p, q if math.isfinite(q) else 1.0, 1.0)
    if (span + 56) * largest_power > 900 or max(1.0, p) / q > 900:
        return None
    # A unit cost and a cost of order machine epsilon can coexist even when
    # both are normal. Leave widely separated coordinate scales to the proof.
    if span * max(p, 1.0) > 28:
        return None
    a, b = (np.ldexp(t.astype(np.float64, copy=False), -int(hi)) for t in (x, y))
    n, m = len(a), len(b)
    costs = np.empty((n + 1, m + 1))
    costs[:n, :m] = cdist(a, b, metric="minkowski", p=q)
    factor = 2.0 ** (1.0 / q - 1.0)
    costs[:n, m] = np.abs(a[:, 1] - a[:, 0]) * factor
    costs[n, :m] = np.abs(b[:, 1] - b[:, 0]) * factor
    costs[n, m] = 0.0
    np.power(costs, p, out=costs)
    largest = costs.max()
    smallest = np.min(costs, where=costs > 0, initial=np.inf)
    if not np.isfinite(largest) or smallest < largest * 2.0 ** -28:
        return None
    rows, cols, _ = transport_plan(costs, num_iter_max)
    real = (rows < n) & (cols < m)
    return rows[real], cols[real]


def _binary_points(x, y):
    # Inputs are finite binary floats. Clearing a common power-of-two
    # denominator makes differences and comparisons exact at every magnitude.
    ratios = [[tuple(float(v).as_integer_ratio() for v in pt) for pt in t] for t in (x, y)]
    denominator = max(d for points in ratios for pt in points for _, d in pt)
    return [[tuple(n * (denominator // d) for n, d in pt) for pt in pts] for pts in ratios]


def _row_minima(x, y, q):
    def key(u, v):
        if q == 1:
            return u + v
        if q == 2:
            return u * u + v * v
        if math.isinf(q):
            return max(u, v)
        return (max(u, v), min(u, v))

    used = set()
    rows, cols = [], []
    for i, (birth, death) in enumerate(x):
        # Twice the coordinate displacements keep the midpoint integral.
        gap = abs(death - birth)
        keys = [key(2 * abs(birth - a), 2 * abs(death - b)) for a, b in y]
        keys.append(key(gap, gap))
        best = min(keys)
        if isinstance(best, tuple) and any(best[1] > k[1] for k in keys):
            return None  # Neither sorted coordinate may exceed the competitor's.
        j = next((j for j, k in enumerate(keys) if k == best and j not in used), None)
        if j is None:
            return None
        if j < len(y):
            rows.append(i)
            cols.append(j)
            used.add(j)
    # Each row contributes at least its minimum. This feasible assignment
    # attains that bound if the remaining columns have zero diagonal cost.
    if any(a != b and j not in used for j, (a, b) in enumerate(y)):
        return None
    return np.asarray(rows, dtype=np.intp), np.asarray(cols, dtype=np.intp)


def _quadratic_assignment(x, y):
    if len(x) > len(y):
        plan = _quadratic_assignment(y, x)
        return (plan[1], plan[0]) if plan is not None else None

    # Start with every point on the diagonal. A real match can save its two
    # diagonal costs minus its point cost. Zero savings means leave both on
    # the diagonal, so every row can be assigned a distinct column.
    y_cost = [(d - b) ** 2 for b, d in y]
    residuals, minima = [], []
    for b, d in x:
        x_cost = (d - b) ** 2
        row = [min(0, 2 * ((b - u) ** 2 + (d - v) ** 2) - x_cost - yc)
               for (u, v), yc in zip(y, y_cost)]
        low = min(row)
        residuals.append([c - low for c in row])
        minima.append(low)

    # Reserve the most expensive-to-displace rows' preferred columns first.
    order = sorted(range(len(x)), key=lambda i: sorted(residuals[i])[1], reverse=True)
    available = set(range(len(y)))
    chosen = [0] * len(x)
    for i in order:
        chosen[i] = min(available, key=residuals[i].__getitem__)
        available.remove(chosen[i])
    upper = sum(row[j] for row, j in zip(residuals, chosen))
    for attempt in range(2):
        if upper == 0:
            break
        # An edge above the feasible upper bound cannot improve the plan.
        # Divide the remaining integers by their gcd before converting them.
        divisor = upper
        for row in residuals:
            for c in row:
                if c <= upper:
                    divisor = math.gcd(divisor, c)
                if divisor == 1:
                    break
            if divisor == 1:
                break
        cap = upper // divisor + 1
        shift = max(0, (cap * len(x)).bit_length() - 48)
        if shift and attempt:
            return None
        costs = np.array([[(c // divisor if c <= upper else cap) >> shift for c in row]
                          for row in residuals], dtype=np.float64)
        _, chosen = linear_sum_assignment(costs)
        if not shift:
            break  # All costs and assignment sums fit exactly in float64.
        improved = sum(row[j] for row, j in zip(residuals, chosen))
        if improved >= upper:
            return None
        upper = improved
    rows = np.array([i for i, j in enumerate(chosen) if residuals[i][j] + minima[i] < 0],
                    dtype=np.intp)
    return rows, np.asarray(chosen, dtype=np.intp)[rows]


def _singleton(x, y, p, q):
    (a, b), (c, d) = x[0], y[0]
    hi, lo = sorted((2 * abs(a - c), 2 * abs(b - d)), reverse=True)
    g, h = sorted((abs(b - a), abs(d - c)), reverse=True)
    if hi <= g:
        direct = True
    elif g == 0:
        direct = False
    elif q in (1, 2, math.inf) and p <= 16 and float(p).is_integer() and (q != 2 or p % 2 == 0):
        power = int(p)
        if math.isinf(q):
            direct = hi ** power <= g ** power + h ** power
        else:
            order = int(q)
            direct = (hi ** order + lo ** order) ** (power // order) <= (
                2 ** (power // order) * (g ** power + h ** power)
            )
    elif p == 1 and q == 2:
        direct = hi * hi + lo * lo <= 2 * (g + h) ** 2
    else:
        # Divide out the common diagonal factor 2**(1/q). Compare p times
        # log(power_mean_q(hi, lo) / g) with log(1 + (h/g)**p).
        def log_ratio(u, v):
            if not u:
                return -math.inf
            if v <= 2 * u and u <= 2 * v:
                return math.log1p((u - v) / v)
            return math.log(u) - math.log(v)

        relative = log_ratio(hi, g)
        if not math.isinf(q):
            relative += math.log1p(0.5 * math.expm1(q * log_ratio(lo, hi))) / q
        direct = p * relative <= math.log1p(math.exp(p * log_ratio(h, g)))
    indices = np.arange(int(direct), dtype=np.intp)
    return indices, indices


def wide_matching(x, y, p, q, num_iter_max):
    """Return real index pairs for two nonempty finite diagrams, or None."""
    if len(x) == len(y) == 1:
        return _singleton(*_binary_points(x, y), p, q)
    plan = _scaled_matching(x, y, p, q, num_iter_max)
    if plan is not None:
        return plan
    a, b = _binary_points(x, y)
    plan = _row_minima(a, b, q)
    if plan is not None:
        return plan
    plan = _row_minima(b, a, q)
    if plan is not None:
        return plan[1], plan[0]
    return _quadratic_assignment(a, b) if p == q == 2 else None
