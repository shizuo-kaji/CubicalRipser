/* SPDX-License-Identifier: LGPL-3.0-or-later
 * This file is part of CubicalRipser.
 * See LICENSE and COPYING in the project root for full license terms.
 */
/* zigzag_reduction.h

Ordinary persistence of the coned filtration of FastZigzag

    {w} ⊂ L_1 ∪ {w} ⊂ ... ⊂ L_n ∪ {w} = K ⊂ K ∪ w·L_{2n-1} ⊂ ... ⊂ K ∪ w·K,

built over the run table: rank 0 is the cone vertex w, rank 1 + r is run r in
addition order, and rank 2n - k is the cone w·(deletion_order[k]).  A cell of
rank q enters at index q, so ranks double as filtration values.

When top_dim == 0, H_0 is computed directly on the 1-skeleton via forward
elder-rule union-find, reverse elder-rule union-find, and a dynamic
minimum-addition-rank spanning forest of L.  For top_dim >= 1, higher
dimensions use boundary-matrix reduction with clearing (twist), from the top
dimension down, over F_2 or F_p, with a hierarchical bit-tree accumulator,
compact arena cache, one-facet pivot fast path, and minimum-addition-rank
cone-triangle cycles.  Surviving zigzag intervals are filtered and emitted
directly as pairs are discovered.
*/

#pragma once

#include <cstdint>
#include <vector>

#include "interrupt.h"
#include "zigzag.h"
#include "zigzag_runs.h"

void reduce_coned_filtration(const ZigzagRunTable &table,
                             const ZigzagMasks &masks, bool tconstruction,
                             int top_dim, bool exhaustive, uint32_t modulus,
                             cubicalripser::Interrupt *interrupt,
                             std::vector<ZigzagInterval> &out_intervals);
