#ifndef CONFIG_H
#define CONFIG_H

#include <cfloat>
#include <cstdint>
#include <string>

enum calculation_method { LINKFIND, ALEXANDER};
enum output_location { LOC_NONE, LOC_YES};
enum file_format { DIPHA, PERSEUS, NUMPY, CSV };


struct Config {
	std::string filename = "";
	std::string output_filename = "output.csv"; //default output filename
	file_format format;
	calculation_method method = LINKFIND;
	double threshold = DBL_MAX;
	int maxdim=3;  // compute PH up to this dimension
	bool print = false; // flag for printing persistence pairs to stdout
	bool verbose = false;
	bool tconstruction = false; // T-construction or V-construction
	bool embedded = false; // embed image in the sphere (for alexander duality)
	// Input axes whose two ends are identified (bit a for axis a), so the
	// domain is a torus along them.  0 = no periodic axis.
	uint8_t periodic = 0;
	output_location location = LOC_YES; // flag for saving location
	int min_recursion_to_cache = 0; // num of minimum recursions for a reduced column to be cached
	uint32_t cache_size = 1 << 31; // the maximum number of reduced columns to be cached
	int maxiter = 1000000; // maximum number of iterations for each column (for debug)
	bool vector_working_column = false; // use sorted-vector working columns even for 4D H1
	bool explicit_clearing = true; // compress pivots to a bitset before clearing next-dim columns
	bool representatives = false; // direct homology reduction is requested by the Python API
	// Worker threads for the parallelisable phases (grid scans and sorts).
	// 1 = sequential (default: identical to the historical code path and safe to
	// nest inside a caller that already parallelises over images).
	// 0 = auto (hardware concurrency, or CRIPSER_NUM_THREADS).
	int num_threads = 1;
};

#endif
