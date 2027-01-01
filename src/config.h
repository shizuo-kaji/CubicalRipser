/* SPDX-License-Identifier: LGPL-3.0-or-later
 * This file is part of CubicalRipser.
 * See LICENSE and COPYING in the project root for full license terms.
 */
#ifndef CONFIG_H
#define CONFIG_H

#include <cfloat>
#include <cstdint>

enum calculation_method { LINKFIND, ALEXANDER};

namespace cubicalripser { class Interrupt; }

struct Config {
	calculation_method method = LINKFIND;
	double threshold = DBL_MAX;
	int maxdim=3;  // compute PH up to this dimension
	bool verbose = false;
	bool tconstruction = false; // T-construction or V-construction
	bool embedded = false; // embed image in the sphere (for alexander duality)
	// Input axes whose two ends are identified (bit a for axis a), so the
	// domain is a torus along them.  0 = no periodic axis.
	uint8_t periodic = 0;
	int min_recursion_to_cache = 0; // num of minimum recursions for a reduced column to be cached
	uint32_t cache_size = 1 << 31; // the maximum number of reduced columns to be cached
	bool representatives = false; // homology cycles are requested by the Python API
	// Worker threads.  The reductions of compute_pairs*.cpp and the
	// union-find of joint_pairs.cpp run on one thread for every value.  0 = auto
	// (default: hardware concurrency, or CRIPSER_NUM_THREADS; small inputs
	// use fewer).  1 = none (for maxdim >= 1, 2D input still has H_0 and H_1
	// computed on two threads).
	int num_threads = 0;
	// Compute 3D/4D input from the cells that apparent
	// pairs leave unpaired (critical_pairs.cpp), on num_threads workers, with
	// the output of the reduction in compute_pairs.cpp, which false selects;
	// min_recursion_to_cache and cache_size are read only by that one.  The
	// CRIPSER_CRITICAL environment variable (1, true, yes or on; 0, false, no
	// or off) overrides it.
	bool critical_cells = true;
	// Coefficients in F_p for this prime p (below 2^31).  Only 3D/4D input
	// depends on it: 1D and 2D input, H_0 and the top dimension of input that
	// is not a 3- or 4-torus give the same output for every p.  The paths are
	// those over F_2, except that top_dim on a 3- or 4-torus computes in full.
	uint32_t modulus = 2;
	// Asked now and then whether to stop (interrupt.h); null = never stop.
	cubicalripser::Interrupt *interrupt = nullptr;
};

#endif
