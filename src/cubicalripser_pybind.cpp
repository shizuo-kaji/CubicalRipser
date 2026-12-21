/*
This file is part of CubicalRipser
Copyright 2017-2018 Takeki Sudo and Kazushi Ahara.
Modified by Shizuo Kaji

This program is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE.  See the GNU Lesser General Public License for more details.
You should have received a copy of the GNU Lesser General Public License along
with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

#include <cfloat>
#include <cstdint>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "cube.h"
#include "write_pairs.h"
#include "config.h"
#include "dense_cubical_grids.h"
#include "persistence.h"
#include "representatives.h"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

namespace nb = nanobind;
void bind_zigzag(nb::module_ &m);

namespace {

// Returned ndarray exposes the stable ABI-friendly numpy framework.
using ResultArray = nb::ndarray<nb::numpy, double, nb::ndim<2>>;

// The periodic input axes, bit a for axis a: `periodic` is one truth value
// for every axis, or a sequence of them, one per axis.
uint8_t periodic_axes(nb::handle periodic, size_t ndim) {
    const uint8_t all = static_cast<uint8_t>((1u << ndim) - 1u);
    const auto truth = [](nb::handle h) {
        const int t = PyObject_IsTrue(h.ptr());
        if (t < 0) throw nb::python_error();
        return t != 0;
    };
    if (nb::isinstance<nb::str>(periodic) || nb::isinstance<nb::bytes>(periodic)) {
        throw nb::type_error("periodic must be a bool or a sequence of bools, one per axis");
    }
    PyObject *it = PyObject_GetIter(periodic.ptr());
    if (it == nullptr) { // a single value
        PyErr_Clear();
        return truth(periodic) ? all : 0;
    }
    const nb::object iterator = nb::steal(it);
    uint8_t mask = 0;
    size_t count = 0;
    while (PyObject *item = PyIter_Next(it)) {
        const nb::object entry = nb::steal(item);
        if (count < ndim && truth(entry)) mask |= static_cast<uint8_t>(1u << count);
        ++count;
    }
    if (PyErr_Occurred()) throw nb::python_error();
    if (count != ndim) {
        throw std::invalid_argument(
            "periodic has " + std::to_string(count) + " entries but the input has " +
            std::to_string(ndim) + " axes");
    }
    return mask;
}

// Persistent homology of `img` under the requested construction.
template <typename Input>
nb::object computePH(
    bool tconstruction, nb::ndarray<const Input, nb::any_contig, nb::device::cpu> img,
    int maxdim, bool top_dim, bool embedded, bool representatives,
    int n_threads, double threshold, nb::handle periodic, bool critical,
    int64_t coeff)
{
    if (representatives && top_dim) {
        throw std::invalid_argument(
            "representatives=True is not supported with top_dim=True; "
            "top_dim uses an Alexander-duality shortcut rather than direct homology");
    }
    Config config;
    config.modulus = checked_modulus(coeff);
    if (representatives && config.modulus != 2) {
        throw std::invalid_argument(
            "representatives=True is supported with coeff=2 only");
    }
    config.tconstruction = tconstruction;
    config.representatives = representatives;
    config.num_threads = n_threads;
    config.critical_cells = critical;
    config.threshold = checked_threshold(threshold);

    const size_t nd = img.ndim();
    if (nd < 1 || nd > 4) {
        throw std::invalid_argument("computePH: input array must have 1 to 4 dimensions");
    }

    // Contiguous NumPy views can still start at an arbitrary byte offset.
    if (reinterpret_cast<std::uintptr_t>(img.data()) % alignof(Input))
        throw std::invalid_argument("computePH requires aligned input; use compute_ph for unaligned arrays");

    // any_contig accepts either C- or F-contiguous arrays. Determine which,
    // by nanobind's rule: the stride of an axis of length 1 can be anything
    // (0 in np.asfortranarray(a)[None], 1 in np.moveaxis(a[..., None], -1, 0)),
    // so it cannot tell them apart.  Strides are in elements.  An array that
    // is both is the same in either order.
    bool fortran_order = false;
    if (nd > 1) {
        int64_t c_stride = 1;
        for (size_t i = nd; i-- > 0;) {
            if (img.shape(i) != 1 && img.stride(i) != c_stride) {
                fortran_order = true;
                break;
            }
            c_stride *= static_cast<int64_t>(img.shape(i));
        }
    }

    // Check before narrowing to the grid's 32-bit axis lengths.
    for (size_t i = 0; i < nd; ++i) {
        if (img.shape(i) > UINT32_MAX - 4u)
            throw std::invalid_argument("input axis too large for the padded grid");
    }
    const uint8_t ndim = static_cast<uint8_t>(nd);
    config.periodic = periodic_axes(periodic, nd);
    config.maxdim = maxdim;
    const uint32_t sx = static_cast<uint32_t>(img.shape(0));
    const uint32_t sy = (nd > 1) ? static_cast<uint32_t>(img.shape(1)) : 1u;
    const uint32_t sz = (nd > 2) ? static_cast<uint32_t>(img.shape(2)) : 1u;
    const uint32_t sw = (nd > 3) ? static_cast<uint32_t>(img.shape(3)) : 1u;
    config.embedded = embedded;
    if (top_dim) {
        config.method = ALEXANDER;
    }

    DenseCubicalGrids dcg(config, ndim, sx, sy, sz, sw);

    // The grid build and the PH computation touch nothing but the raw input
    // buffer and C++ state, so the GIL can be dropped for the whole of it.  The
    // caller's frame keeps `img` alive, so `img.data()` stays valid.  Without
    // this, threaded batch processing over many images serialises completely.
    // It must be re-acquired before any Python object is created below.
    const Persistence persistence = [&] {
        nb::gil_scoped_release no_gil;
        return compute_persistence(dcg, img.data(), fortran_order, config);
    }(); // GIL re-acquired here
    const std::vector<WritePairs> &writepairs = persistence.pairs;
    const InputCoordinates &input_voxel = persistence.input_voxel;
    const int64_t p = static_cast<int64_t>(writepairs.size());
    const int num_axes = (dcg.dim > 3) ? 4 : 3;
    const int num_column = 3 + 2 * num_axes;

    // Allocate an owned buffer; nanobind takes ownership via the capsule and
    // frees it once the Python array has no remaining references.
    double *data_ptr = new double[static_cast<size_t>(p) * static_cast<size_t>(num_column)];
    for (int64_t i = 0; i < p; ++i) {
        const size_t offset = static_cast<size_t>(i) * static_cast<size_t>(num_column);
        data_ptr[offset + 0] = writepairs[i].dim;
        data_ptr[offset + 1] = writepairs[i].birth;
        data_ptr[offset + 2] = writepairs[i].death;
        const WritePairs &wp = writepairs[i];
        const auto b = input_voxel(wp.birth_x, wp.birth_y, wp.birth_z, wp.birth_w);
        const auto d = input_voxel(wp.death_x, wp.death_y, wp.death_z, wp.death_w);
        for (int a = 0; a < num_axes; ++a) {
            data_ptr[offset + 3 + a] = static_cast<double>(b[a]);
            data_ptr[offset + 3 + num_axes + a] = static_cast<double>(d[a]);
        }
    }

    nb::capsule owner(data_ptr, [](void *p) noexcept { delete[] static_cast<double *>(p); });
    const size_t shape[2] = { static_cast<size_t>(p), static_cast<size_t>(num_column) };
    ResultArray result(data_ptr, 2, shape, owner);
    if (!representatives) {
        return nb::cast(result);
    }

    // The ordinary PH calculation above deliberately remains unchanged.  Only
    // this opt-in branch performs direct boundary reduction with column
    // tracking, which is what supplies homology (rather than cohomology)
    // cycles.
    const auto representative_cycles = [&] {
        nb::gil_scoped_release no_gil;
        return compute_homology_representatives(&dcg, config);
    }();

    struct RepresentativeKey {
        uint8_t dim;
        uint64_t birth;
        uint64_t death;

        bool operator==(const RepresentativeKey &other) const {
            return dim == other.dim && birth == other.birth && death == other.death;
        }
    };
    struct RepresentativeKeyHash {
        size_t operator()(const RepresentativeKey &key) const {
            const uint64_t mixed = key.birth ^ (key.death + 0x9e3779b97f4a7c15ULL +
                                                 (key.birth << 6U) + (key.birth >> 2U));
            return std::hash<uint64_t>{}(mixed ^ (static_cast<uint64_t>(key.dim) << 56U));
        }
    };
    const auto double_bits = [](double value) {
        uint64_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        return bits;
    };
    // The two reductions may give a value of zero different signs: they take
    // a cell's birth from its vertices (V) or top cells (T) in different
    // orders, and the PH reports a class whose dual root is a cell at the
    // threshold with that cell's value (-0.0 when the threshold is 0.0, as for
    // a zero pixel embedded).
    const auto value_bits = [&double_bits](double value) {
        return double_bits(value == 0.0 ? 0.0 : value);
    };

    // Multiple intervals can have equal endpoints.  Keep each group in its
    // reduction order and consume one cycle per ordinary output row, thereby
    // preserving the established persistence-table order for the public API.
    // A row takes the next cycle with the same endpoints bit for bit, and
    // only when none is left the next one equal in value.
    struct CycleGroup {
        std::vector<size_t> cycles;
        size_t next = 0;
    };
    using CycleGroups =
        std::unordered_map<RepresentativeKey, CycleGroup, RepresentativeKeyHash>;
    CycleGroups exact_groups;
    CycleGroups value_groups;
    exact_groups.reserve(representative_cycles.size());
    for (size_t i = 0; i < representative_cycles.size(); ++i) {
        const auto &cycle = representative_cycles[i];
        exact_groups[{cycle.dim, double_bits(cycle.birth), double_bits(cycle.death)}]
            .cycles.push_back(i);
        value_groups[{cycle.dim, value_bits(cycle.birth), value_bits(cycle.death)}]
            .cycles.push_back(i);
    }
    std::vector<bool> taken(representative_cycles.size(), false);
    static constexpr size_t kNone = static_cast<size_t>(-1);
    const auto take = [&taken](CycleGroups &groups, const RepresentativeKey &key) -> size_t {
        const auto found = groups.find(key);
        if (found == groups.end()) return kNone;
        CycleGroup &group = found->second;
        while (group.next < group.cycles.size() && taken[group.cycles[group.next]])
            ++group.next;
        if (group.next == group.cycles.size()) return kNone;
        const size_t i = group.cycles[group.next++];
        taken[i] = true;
        return i;
    };

    nb::list python_cycles;
    for (const auto &pair : writepairs) {
        size_t i = take(exact_groups,
                        {pair.dim, double_bits(pair.birth), double_bits(pair.death)});
        if (i == kNone) {
            i = take(value_groups,
                     {pair.dim, value_bits(pair.birth), value_bits(pair.death)});
        }
        if (i == kNone) {
            throw std::runtime_error(
                "representatives: direct homology reduction did not reproduce a persistence interval");
        }

        const auto &cycle = representative_cycles[i];
        nb::list python_chain;
        for (const Cube &cell : cycle.cells) {
            // Lists keep the variable ambient dimension simple while remaining
            // directly usable as ``np.asarray(cycle, dtype=np.uint32)``.
            nb::list encoded_cell;
            encoded_cell.append(cell.x());
            encoded_cell.append(cell.y());
            encoded_cell.append(cell.z());
            if (dcg.dim == 4) {
                encoded_cell.append(cell.w());
                encoded_cell.append(cell.m());
            } else {
                encoded_cell.append(cell.m());
            }
            python_chain.append(std::move(encoded_cell));
        }
        python_cycles.append(std::move(python_chain));
    }

    return nb::make_tuple(nb::cast(result), std::move(python_cycles));
}

// computePH of one construction, as bound in the module.
template <bool TConstruction, typename Input>
nb::object computePH_construction(
    nb::ndarray<const Input, nb::any_contig, nb::device::cpu> img, int maxdim, bool top_dim,
    bool embedded, const std::string & /*location*/, bool representatives,
    int n_threads, double threshold, nb::handle periodic, bool critical,
    int64_t coeff)
{
    return computePH(TConstruction, std::move(img), maxdim, top_dim, embedded,
                     representatives, n_threads, threshold, periodic, critical,
                     coeff);
}

} // namespace

NB_MODULE(_cripser, m) {
    m.doc() = "Persistent homology of cubical complexes (CubicalRipser)";

    const auto def_computePH = [&m](const char *name, auto function, auto arr, const char *doc) {
        m.def(name, function, doc,
              arr, nb::arg("maxdim") = 3, nb::arg("top_dim") = false,
              nb::arg("embedded") = false, nb::arg("location") = "yes",
              nb::arg("representatives") = false, nb::arg("n_threads") = 0,
              nb::arg("threshold") = DBL_MAX, nb::arg("periodic") = false,
              nb::arg("critical") = true, nb::arg("coeff") = 2);
    };
    // Match float32 exactly. Keep the double overload as the only
    // conversion target, including for integers beyond float32 precision.
    const char *v = "Compute Persistent Homology (V-construction)";
    const char *t = "Compute Persistent Homology (T-construction)";
    def_computePH("computePH", &computePH_construction<false, float>, nb::arg("arr").noconvert(), v);
    def_computePH("computePH", &computePH_construction<false, double>, nb::arg("arr"), v);
    def_computePH("computePH_T", &computePH_construction<true, float>, nb::arg("arr").noconvert(), t);
    def_computePH("computePH_T", &computePH_construction<true, double>, nb::arg("arr"), t);

    bind_zigzag(m);

#ifdef VERSION_INFO
    m.attr("__version__") = VERSION_INFO;
#else
    m.attr("__version__") = "dev";
#endif
}
