// SPDX-License-Identifier: LGPL-3.0-or-later
/* union_find.h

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
#include <limits>
#include <stdexcept>
#include <vector>
#include "dense_cubical_grids.h"

using namespace std;

// Path-compression find for a flat parent array (parent[root] == root).
inline uint32_t uf_find(std::vector<uint32_t>& parent, uint32_t x) {
	uint32_t r = x;
	while (parent[r] != r) r = parent[r];
	while (parent[x] != r) {
		uint32_t nxt = parent[x];
		parent[x] = r;
		x = nxt;
	}
	return r;
}

// uf_find on a union-find that also keeps, in parity[x], a parity (an xor of
// bits) of the step from x to parent[x]: to_root is that of the path from x
// to its root, and the compressed path keeps the parities to the root.
inline uint32_t uf_find_parity(std::vector<uint32_t>& parent,
                               std::vector<uint8_t>& parity, uint32_t x,
                               uint8_t& to_root) {
	uint32_t root = x;
	uint8_t acc = 0;
	while (parent[root] != root) {
		acc ^= parity[root];
		root = parent[root];
	}
	to_root = acc;
	while (parent[x] != root) {
		const uint32_t next = parent[x];
		const uint8_t step = parity[x];
		parent[x] = root;
		parity[x] = acc;
		acc ^= step;
		x = next;
	}
	return root;
}

// Adds w to an F_2 basis of `bits`-bit words, basis[b] the one with highest
// bit b (0 when there is none).  Returns true when w was independent of it.
inline bool add_to_basis(uint8_t* basis, int bits, uint8_t w) {
	for (int b = bits - 1; b >= 0 && w != 0; --b) {
		if (((w >> b) & 1) == 0) continue;
		if (basis[b] == 0) {
			basis[b] = w;
			return true;
		}
		w ^= basis[b];
	}
	return false;
}

class UnionFind{
private:
	vector<uint32_t> parent;
public:
	vector<double> birthtime;
	uint64_t present{0}; // vertices below the threshold
	UnionFind(DenseCubicalGrids* _dcg);
	uint64_t find(uint64_t x);
	void link(uint64_t x, uint64_t y);
};

inline UnionFind::UnionFind(DenseCubicalGrids* _dcg) {
	const uint64_t n = static_cast<uint64_t>(_dcg->ax) * _dcg->ay * _dcg->az * _dcg->aw;
	if (n > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
		throw std::length_error("UnionFind supports at most 2^32-1 vertices");
	}
	parent.resize(static_cast<size_t>(n));
	birthtime.resize(static_cast<size_t>(n));

	const double threshold = _dcg->threshold;
	const size_t total_rows =
	    static_cast<size_t>(_dcg->ay) * _dcg->az * _dcg->aw;
	const unsigned workers = cubicalripser::worker_count(
	    _dcg->config->num_threads, static_cast<size_t>(n), size_t{1} << 17);
	if (workers <= 1 || total_rows < 2) {
		uint32_t i=0;
		auto append_vertex = [&](double birth) {
			parent[i] = i;
			birthtime[i] = birth;
			present += birth < threshold;
			++i;
		};
		// Vertex index x + ax * (y + ay * (z + az * w)).  The grid is padded
		// (`dense`): the planar storage is used only by the 1D/2D path, which
		// computes H_0 itself.
		if (!_dcg->config->tconstruction) {
			for (uint32_t w = 0; w < _dcg->aw; ++w) {
				for (uint32_t z = 0; z < _dcg->az; ++z) {
					for (uint32_t y = 0; y < _dcg->ay; ++y) {
						for (uint32_t x = 0; x < _dcg->ax; ++x) {
							append_vertex(*_dcg->cell_ptr(x, y, z, w));
						}
					}
				}
			}
		} else {
			for (uint32_t w = 0; w < _dcg->aw; ++w) {
				for (uint32_t z = 0; z < _dcg->az; ++z) {
					for (uint32_t y = 0; y < _dcg->ay; ++y) {
						for (uint32_t x = 0; x < _dcg->ax; ++x) {
							append_vertex(_dcg->getBirth(x, y, z, w, 0, 0));
						}
					}
				}
			}
		}
		return;
	}

	std::vector<uint64_t> counts(workers, 0);
	const uint32_t ax = _dcg->ax, ay = _dcg->ay, az = _dcg->az;
	const int64_t sx = _dcg->stride(0);
	const bool tcon = _dcg->config->tconstruction;
	uint32_t *const par = parent.data();
	double *const bt = birthtime.data();
	cubicalripser::parallel_blocks(
	    total_rows, workers,
	    [_dcg, par, bt, &counts, ax, ay, az, sx, tcon, threshold,
	     interrupt = _dcg->config->interrupt](
	        unsigned worker, size_t r_begin, size_t r_end) {
		    uint64_t local_present = 0;
		    for (size_t r = r_begin; r < r_end; ++r) {
			    if ((r & 63) == 0) cubicalripser::check_interrupt(interrupt);
			    const uint32_t y = static_cast<uint32_t>(r % ay);
			    const size_t rz = r / ay;
			    const uint32_t z = static_cast<uint32_t>(rz % az);
			    const uint32_t w = static_cast<uint32_t>(rz / az);
			    const double *const row = _dcg->cell_ptr(0, y, z, w);
			    uint32_t i = static_cast<uint32_t>(r * ax);
			    for (uint32_t x = 0; x < ax; ++x, ++i) {
				    const double *const p = row + x * sx;
				    const double birth = tcon ? _dcg->birth_at(p, 0, 0) : *p;
				    par[i] = i;
				    bt[i] = birth;
				    local_present += birth < threshold;
			    }
		    }
		    counts[worker] = local_present;
	    },
	    _dcg->config->interrupt);
	for (uint64_t c : counts) present += c;
}

// find the root of a node x (specified by the index)
inline uint64_t UnionFind::find(uint64_t x){
	return uf_find(parent, static_cast<uint32_t>(x));
}

// merge nodes x and y (they should be root nodes); older will be the new parent
inline void UnionFind::link(uint64_t x, uint64_t y){
	if (x == y) return;
	const double bx = birthtime[x];
	const double by = birthtime[y];
	if (bx >= by){
		parent[static_cast<uint32_t>(x)] = static_cast<uint32_t>(y);
	} else {
		parent[static_cast<uint32_t>(y)] = static_cast<uint32_t>(x);
	}
}
