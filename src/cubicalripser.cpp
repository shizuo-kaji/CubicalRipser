// SPDX-License-Identifier: LGPL-3.0-or-later
/*
This file is part of CubicalRipser
Copyright 2017-2018 Takeki Sudo and Kazushi Ahara.
Modified by Shizuo Kaji

This program is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE. See the GNU Lesser General Public License for more details.
You should have received a copy of the GNU Lesser General Public License along
with this program. If not, see <http://www.gnu.org/licenses/>.
*/

#include <fstream>
#include <iostream>
#include <algorithm>
#include <vector>
#include <unordered_map>
#include <string>
#include <type_traits>
#include <cstdint>
#include <chrono>
#include <stdexcept>
#include <cctype>
#include <cstdlib>
#include <array>
#include <iomanip>
#include <limits>
#include <map>

#include "build_info.h"
#include "cube.h"
#include "dense_cubical_grids.h"
#include "write_pairs.h"
#include "config.h"
#include "persistence.h"
#include "image_io.h"
#include "npy.hpp"

namespace {

class Timer {
    using Clock = std::chrono::system_clock;
    using TimePoint = Clock::time_point;

public:
    Timer() : start_(Clock::now()) {}

    [[nodiscard]] int64_t milliseconds() const {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            Clock::now() - start_
        ).count();
    }

private:
    TimePoint start_;
};

void print_usage(const char* program) {
    std::cerr << "Usage: " << program << " [options] input_filename\n"
              << "\nOptions:\n\n"
              << "  --help, -h          print this screen\n"
              << "  --verbose, -v       enable verbose output\n"
              << "  --threshold <t>, -t include cells with birth below <t>\n"
              << "  --maxdim <t>, -m    compute persistent homology up to dimension <t>\n"
              << "  --threads <n>       worker count (default 0: every core; 1: one thread)\n"
              << "  --no-critical       reduce every cell of 3D/4D input on one thread instead\n"
              << "                      of computing from its critical cells (default\n"
              << "                      --critical); same output\n"
              << "  --algorithm, -a     algorithm for the 0-dim persistent homology; only\n"
              << "                    link_find (union-find) is available\n"
              << "  --coeff <p>         coefficients in F_p for a prime p below 2^31 (default 2)\n"
              << "  --min_recursion_to_cache, -mc  minimum number of recursion for a reduced column to be cached\n"
              << "                      (this and --cache_size: with --no-critical only)\n"
              << "  --cache_size, -c    maximum number of reduced columns to be cached\n"
              << "  --output, -o        name of the output file\n"
              << "  --print, -p         print persistence pairs on console\n"
              << "  --top_dim           compute only for top dimension using Alexander duality\n"
              << "  --embedded, -e      embed the input for Alexander duality\n"
              << "  --periodic          identify the two ends of every axis (compute on the torus)\n"
              << "  --location, -l      whether CSV output includes creator/destroyer locations:\n"
              << "                    yes     (default)\n"
              << "                    none\n"
              << std::endl;
}

template <typename Number>
Number parse_number(const std::string& text, const char* name) {
    try {
        size_t end;
        Number value;
        if constexpr (std::is_same_v<Number, int>) {
            value = std::stoi(text, &end);
        } else {
            value = std::stod(text, &end);
        }
        if (text.find_first_not_of(" \t\r\n\f\v", end) == std::string::npos) {
            return value;
        }
    } catch (const std::logic_error&) {
        // stoi and stod throw for a missing number or an out-of-range value.
    }
    throw std::runtime_error(std::string("Invalid ") + name + " value");
}

struct CliOptions {
    Config config;
    std::string filename;
    std::string output_filename = "output.csv";
    bool print = false;
    bool csv_locations = true;

    CliOptions(int argc, char** argv) {
        for (int i = 1; i < argc; ++i) {
            std::string arg(argv[i]);

            if (arg == "--help" || arg == "-h") {
                print_usage(argv[0]);
                std::exit(0);
            }
            else if (arg == "--verbose" || arg == "-v") {
                config.verbose = true;
            }
            else if (arg == "--threshold" || arg == "-t") {
                if (i + 1 >= argc) throw std::runtime_error("Missing threshold value");
                config.threshold = parse_number<double>(argv[++i], "threshold");
            }
            else if (arg == "--maxdim" || arg == "-m") {
                if (i + 1 >= argc) throw std::runtime_error("Missing maxdim value");
                config.maxdim = parse_number<int>(argv[++i], "maxdim");
            }
            else if (arg == "--algorithm" || arg == "-a") {
                if (i + 1 >= argc) throw std::runtime_error("Missing algorithm value");
                std::string param(argv[++i]);
                if (param == "link_find") {
                    // The only algorithm; --top_dim still applies.
                }
                else if (param == "compute_pairs") {
                    throw std::runtime_error(
                        "The compute_pairs algorithm has been removed; use link_find");
                }
                else {
                    throw std::runtime_error("Invalid algorithm value");
                }
            }
            else if (arg == "--output" || arg == "-o") {
                if (i + 1 >= argc) throw std::runtime_error("Missing output filename");
                output_filename = argv[++i];
            }
            else if (arg == "--min_recursion_to_cache" || arg == "-mc") {
                if (i + 1 >= argc) throw std::runtime_error("Missing min recursion value");
                config.min_recursion_to_cache = parse_number<int>(argv[++i], "min recursion");
            }
            else if (arg == "--cache_size" || arg == "-c") {
                if (i + 1 >= argc) throw std::runtime_error("Missing cache size value");
                config.cache_size = parse_number<int>(argv[++i], "cache size");
            }
            else if (arg == "--print" || arg == "-p") {
                print = true;
            }
            else if (arg == "--embedded" || arg == "-e") {
                config.embedded = true;
            }
            else if (arg == "--periodic") {
                config.periodic = 0xf; // every axis; reduced to the input's in main()
            }
            else if (arg == "--top_dim") {
                config.method = ALEXANDER;
            }
            else if (arg == "--critical") {
                config.critical_cells = true;
            }
            else if (arg == "--no-critical") {
                config.critical_cells = false;
            }
            else if (arg == "--coeff") {
                if (i + 1 >= argc) throw std::runtime_error("Missing coeff value");
                config.modulus = checked_modulus(parse_number<int>(argv[++i], "coeff"));
            }
            else if (arg == "--threads") {
                if (i + 1 >= argc) throw std::runtime_error("Missing threads value");
                config.num_threads = parse_number<int>(argv[++i], "threads");
            }
            else if (arg == "--location" || arg == "-l") {
                if (i + 1 >= argc) throw std::runtime_error("Missing location value");
                std::string param(argv[++i]);
                if (param == "none") {
                    csv_locations = false;
                }
                else if (param != "yes") {
                    throw std::runtime_error("Invalid location value");
                }
            }
            else {
                if (!arg.empty() && arg[0] == '-') {
                    throw std::runtime_error("Unknown option: " + arg);
                }
                if (!filename.empty()) {
                    throw std::runtime_error("Multiple input files specified");
                }
                filename = argv[i];
            }
        }

        if (filename.empty()) {
            throw std::runtime_error("No input file specified");
        }
    }
};

std::string get_file_extension(const std::string& filename) {
    size_t pos = filename.find_last_of('.');
    if (pos == std::string::npos) return "";
    return filename.substr(pos);
}

file_format determine_file_format(const std::string& filename) {
    static const std::unordered_map<std::string, file_format> format_map{{".txt", PERSEUS},
                                                                        {".npy", NUMPY},
                                                                        {".csv", CSV},
                                                                        {".complex", DIPHA}};

    std::string ext = get_file_extension(filename);
    // Convert to lowercase
    std::transform(ext.begin(), ext.end(), ext.begin(),
                  [](unsigned char c){ return std::tolower(c); });

    auto it = format_map.find(ext);
    if (it == format_map.end()) {
        throw std::runtime_error(
            "Unknown input file format (supported: .npy, .txt, .csv, .complex)");
    }
    return it->second;
}

bool file_exists(const std::string& filename) {
    std::ifstream f(filename.c_str());
    return f.good();
}

// The pairs on the console, one per line, with the input-array locations of
// the output file (-1 on every axis outside the input).
void print_pairs(const Persistence& persistence, uint8_t dim) {
    const int num_axes = (dim < 4) ? 3 : 4;
    for (const auto& pair : persistence.pairs) {
        const auto b = persistence.input_voxel(pair.birth_x, pair.birth_y, pair.birth_z, pair.birth_w);
        const auto d = persistence.input_voxel(pair.death_x, pair.death_y, pair.death_z, pair.death_w);
        std::cout << "dim " << static_cast<unsigned int>(pair.dim) << " [" << pair.birth << ","
                  << pair.death << ") birth loc. (";
        for (int a = 0; a < num_axes; ++a) std::cout << (a ? "," : "") << b[a];
        std::cout << "), death loc. (";
        for (int a = 0; a < num_axes; ++a) std::cout << (a ? "," : "") << d[a];
        std::cout << ")\n";
    }
    std::cout << std::flush;
}

void write_output(const Persistence& persistence, uint8_t dim,
                 const CliOptions& options) {
    const std::vector<WritePairs>& writepairs = persistence.pairs;
    const InputCoordinates& input_voxel = persistence.input_voxel;
    const int num_axes = (dim < 4) ? 3 : 4;

    const auto num_pairs = writepairs.size();
    std::cout << "Total number of pairs: " << num_pairs << std::endl;

    const std::string ext = get_file_extension(options.output_filename);
    if (ext == ".csv") {
        std::ofstream out(options.output_filename.c_str());
        if (!out) {
            throw std::runtime_error("Failed to open output file");
        }
        out << std::setprecision(std::numeric_limits<double>::max_digits10);

        for (const auto& pair : writepairs) {
            out << static_cast<unsigned int>(pair.dim) << "," << pair.birth << "," << pair.death;
            if (options.csv_locations) {
                const auto b = input_voxel(pair.birth_x, pair.birth_y, pair.birth_z, pair.birth_w);
                const auto d = input_voxel(pair.death_x, pair.death_y, pair.death_z, pair.death_w);
                for (int a = 0; a < num_axes; ++a) out << "," << b[a];
                for (int a = 0; a < num_axes; ++a) out << "," << d[a];
            }
            out << '\n';
        }
    }
    else if (ext == ".npy") {
        const size_t ncols = 3 + 2 * num_axes; // dim,birth,death,(x1,y1,z1[,w1]),(x2,y2,z2[,w2])
        if (num_pairs > std::numeric_limits<size_t>::max() / sizeof(double) / ncols) {
            throw std::runtime_error("Failed to write NPY file: output size overflows size_t");
        }
        try {
            constexpr size_t kSlabRows = size_t{1} << 18;
            std::vector<double> buf(std::min(num_pairs, kSlabRows) * ncols);
            std::ofstream stream(options.output_filename, std::ofstream::binary);
            if (!stream) {
                throw std::runtime_error("io error: failed to open a file.");
            }
            const std::vector<npy::ndarray_len_t> shape_v = {num_pairs, ncols};
            npy::Typestring typestring_o(buf);
            npy::write_header(stream, typestring_o.str(), false, shape_v);
            for (size_t pos = 0; pos < num_pairs;) {
                const size_t chunk = std::min(kSlabRows, num_pairs - pos);
                write_pair_rows(persistence, pos, chunk, buf.data(), ncols,
                                false, options.config.num_threads);
                stream.write(reinterpret_cast<const char*>(buf.data()),
                             static_cast<std::streamsize>(chunk * ncols * sizeof(double)));
                if (!stream) {
                    throw std::runtime_error("io error: failed writing npy file");
                }
                pos += chunk;
            }
            stream.close();
            if (!stream) {
                throw std::runtime_error("io error: failed writing npy file");
            }
        } catch (const std::exception& e) {
            throw std::runtime_error("Failed to write NPY file: " + std::string(e.what()));
        }
    }
    else if (options.output_filename != "none") {
        std::ofstream out(options.output_filename.c_str(), std::ios::binary);
        if (!out) {
            throw std::runtime_error("Failed to open output file");
        }

        const int64_t magic_number = 8067171840;
        const int64_t type = 2;  // PERSISTENCE_DIAGRAM
        const int64_t num_points = num_pairs;

        out.write(reinterpret_cast<const char*>(&magic_number), sizeof(int64_t));
        out.write(reinterpret_cast<const char*>(&type), sizeof(int64_t));
        out.write(reinterpret_cast<const char*>(&num_points), sizeof(int64_t));

        for (const auto& pair : writepairs) {
            const int64_t dim = pair.dim;
            out.write(reinterpret_cast<const char*>(&dim), sizeof(int64_t));
            out.write(reinterpret_cast<const char*>(&pair.birth), sizeof(double));
            out.write(reinterpret_cast<const char*>(&pair.death), sizeof(double));
        }
    }
}

// cubicalripser computes the V-construction, and tcubicalripser, built from
// this file with CRIPSER_TCONSTRUCTION defined, the T-construction.
#ifdef CRIPSER_TCONSTRUCTION
constexpr bool kTConstruction = true;
#else
constexpr bool kTConstruction = false;
#endif

} // anonymous namespace

int main(int argc, char** argv) {
    try {
        CliOptions options(argc, argv);
        Config& config = options.config;
        config.tconstruction = kTConstruction;

        if (!file_exists(options.filename)) {
            throw std::runtime_error("Input file not found: " + options.filename);
        }

        const file_format format = determine_file_format(options.filename);

        std::cout << "Reading " << options.filename << std::endl;
        InputImage image = read_input_image(options.filename, format, config.threshold);
        config.threshold = checked_threshold(config.threshold);
        DenseCubicalGrids dcg(config, image.dim, image.shape[0], image.shape[1],
                              image.shape[2], image.shape[3]);
        std::cout << "dim = " << static_cast<int>(dcg.dim)
                  << " T-construction = " << config.tconstruction
                  << " method = " << (config.method == ALEXANDER ? "top_dim" : "link_find") << std::endl;
        std::cout << "x : y : z" << (dcg.dim < 4 ? "" : " : w") << " = " << image.shape[0]
                  << " : " << image.shape[1] << " : " << image.shape[2];
        if (dcg.dim == 4) std::cout << " : " << image.shape[3];
        std::cout << std::endl;
        config.periodic &= static_cast<uint8_t>((1u << dcg.dim) - 1u);

        Timer timer;
        const Persistence persistence = compute_persistence(
            dcg, std::move(image.values), image.fortran_order, config);
        if (options.print) print_pairs(persistence, dcg.dim);
        std::map<unsigned, uint64_t> pairs_per_dim;
        for (const auto& pair : persistence.pairs) ++pairs_per_dim[pair.dim];
        for (const auto& [dim, count] : pairs_per_dim) {
            std::cout << "Number of pairs in dim " << dim << ": " << count << std::endl;
        }
        std::cout << "Total computation took " << timer.milliseconds() << " [msec]" << std::endl;

        write_output(persistence, dcg.dim, options);
        return 0;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
}
