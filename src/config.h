#ifndef CONFIG_H
#define CONFIG_H

#include <cfloat>
#include <cstdint>

enum calculation_method { LINKFIND, ALEXANDER};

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
	bool representatives = false; // direct homology reduction is requested by the Python API
	// Workers for the grid scans and the edge sort of the 1D/2D path
	// (ph_2d.cpp) and for the computation from critical cells
	// (critical_pairs.cpp); the other paths do not read it.  0 = auto
	// (default: hardware concurrency, or CRIPSER_NUM_THREADS; small inputs
	// use fewer).  1 = none (for maxdim >= 1, 2D input still has H_0 and H_1
	// computed on two threads).
	int num_threads = 0;
	// Compute 3D/4D input without periodic axes from the cells that apparent
	// pairs leave unpaired (critical_pairs.cpp), on num_threads workers, with
	// the output of the reduction in compute_pairs.cpp, which false selects;
	// min_recursion_to_cache and cache_size are read only by that one.  The
	// CRIPSER_CRITICAL environment variable (1, true, yes or on; 0, false, no
	// or off) overrides it.
	bool critical_cells = true;
	// Coefficients in F_p for this prime p (below 2^31).  Only 3D/4D input
	// depends on it: 1D and 2D input, H_0 and the top dimension of input that
	// is not a 3- or 4-torus give the same output for every p.  For p other
	// than 2, 3D/4D input is reduced cell by cell in compute_pairs_modp.cpp,
	// whatever critical_cells says.
	uint32_t modulus = 2;
};

#endif
