// SPDX-License-Identifier: LGPL-3.0-or-later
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

#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "betti_numbers.h"
#include "build_info.h"
#include "cube.h"
#include "write_pairs.h"
#include "config.h"
#include "dense_cubical_grids.h"
#include "euler_curve.h"
#include "persistence.h"
#include "python_interrupt.h"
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

// A list whose items are all set afterwards.
nb::object list_of_length(Py_ssize_t n) {
    PyObject *list = PyList_New(n);
    if (list == nullptr) throw nb::python_error();
    return nb::steal(list);
}
void set_item(const nb::object &list, Py_ssize_t i, nb::object item) {
    if (!item.is_valid() || PyList_SetItem(list.ptr(), i, item.release().ptr()) != 0)
        throw nb::python_error();
}

// Python's garbage collector is off while this exists, unless it was before.
class NoGarbageCollection {
public:
    NoGarbageCollection()
        : gc(nb::module_::import_("gc")), was_on(nb::cast<bool>(gc.attr("isenabled")())) {
        if (was_on) gc.attr("disable")();
    }
    ~NoGarbageCollection() {
        if (was_on) gc.attr("enable")();
    }
    NoGarbageCollection(const NoGarbageCollection &) = delete;
    NoGarbageCollection &operator=(const NoGarbageCollection &) = delete;

private:
    const nb::module_ gc;
    const bool was_on;
};

// Persistent homology of `img` under the requested construction.
template <typename Input>
nb::object computePH(
    bool tconstruction, nb::ndarray<const Input, nb::any_contig, nb::device::cpu> img,
    int maxdim, bool top_dim, bool embedded, bool representatives,
    int n_threads, double threshold, nb::handle periodic, bool critical,
    int64_t coeff, bool inf_cutoff)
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

    const uint8_t dcg_dim = ndim;
    const size_t num_axes = (dcg_dim > 3) ? 4 : 3;
    const size_t num_column = 3 + 2 * num_axes;
    const Input *const img_ptr = img.data();

    // The grid build, PH computation, optional cycle computation, grid
    // release, and parallel output table fill touch nothing but C++ state, so
    // the GIL stays dropped across all of them.  The caller's frame keeps
    // `img` alive, so `img_ptr` stays valid.  The GIL is re-acquired before
    // any Python object is created below.
    Persistence persistence{{}, InputCoordinates(dcg)};
    std::vector<CycleRepresentative> representative_cycles;
    std::unique_ptr<double[]> data;
    size_t rows = 0;
    without_gil([&](cubicalripser::Interrupt *interrupt) {
        config.interrupt = interrupt;
        persistence = compute_persistence(dcg, img_ptr, fortran_order, config);
        if (representatives) {
            representative_cycles = compute_homology_representatives(&dcg, config);
            dcg.release_values();
        }
        rows = persistence.pairs.size();
        if (rows > std::numeric_limits<size_t>::max() / sizeof(double) / num_column) {
            throw std::length_error("output size overflows size_t");
        }
        data.reset(new double[rows * num_column]);
        write_pair_rows(persistence, 0, rows, data.get(), num_column,
                        inf_cutoff, n_threads, interrupt);
        if (!representatives) {
            std::vector<WritePairs>().swap(persistence.pairs);
        }
        return true;
    }); // GIL re-acquired here
    config.interrupt = nullptr;

    // Allocate an owned buffer; nanobind takes ownership via the capsule and
    // frees it once the Python array has no remaining references.
    nb::capsule owner(data.get(), [](void *p) noexcept { delete[] static_cast<double *>(p); });
    double *const data_ptr = data.release();
    const size_t shape[2] = { rows, num_column };
    ResultArray result(data_ptr, 2, shape, owner);
    if (!representatives) {
        return nb::cast(result);
    }

    const std::vector<WritePairs> &writepairs = persistence.pairs;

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

    // None of the new lists is garbage, and the garbage collector would go
    // through all of them again and again.
    const NoGarbageCollection paused;
    nb::list python_cycles;
    size_t made = 0; // cells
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
        nb::object python_chain = list_of_length(static_cast<Py_ssize_t>(cycle.cells.size()));
        Py_ssize_t at = 0;
        for (const Cube &cell : cycle.cells) {
            // A signal whose handler raises, as that of Ctrl-C, ends this too.
            if ((++made & 0xffff) == 0 && PyErr_CheckSignals() != 0)
                throw nb::python_error();
            // Lists keep the variable ambient dimension simple while remaining
            // directly usable as ``np.asarray(cycle, dtype=np.uint32)``.
            // They are made at their final length: there can be millions.
            const long entries[5] = {static_cast<long>(cell.x()), static_cast<long>(cell.y()),
                                     static_cast<long>(cell.z()),
                                     static_cast<long>(dcg.dim == 4 ? cell.w() : cell.m()),
                                     static_cast<long>(cell.m())};
            nb::object encoded_cell = list_of_length(dcg.dim == 4 ? 5 : 4);
            for (Py_ssize_t a = 0; a < (dcg.dim == 4 ? 5 : 4); ++a)
                set_item(encoded_cell, a, nb::steal(PyLong_FromLong(entries[a])));
            set_item(python_chain, at++, std::move(encoded_cell));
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
    int64_t coeff, bool inf_cutoff)
{
    return computePH(TConstruction, std::move(img), maxdim, top_dim, embedded,
                     representatives, n_threads, threshold, periodic, critical,
                     coeff, inf_cutoff);
}

// Arrays of any memory layout, for the Euler characteristic curve.
template <typename Input> using StridedInput = nb::ndarray<const Input, nb::device::cpu>;
using Grid1D = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

template <typename Input>
EulerImage<Input> euler_image(const StridedInput<Input> &img, bool tconstruction,
                              nb::handle periodic, int n_threads) {
    if (img.ndim() < 1 || img.ndim() > 4) {
        throw std::invalid_argument("the image of an Euler curve must have 1 to 4 dimensions");
    }
    if (reinterpret_cast<std::uintptr_t>(img.data()) % alignof(Input)) {
        throw std::invalid_argument("the image of an Euler curve must be aligned");
    }
    EulerImage<Input> image;
    image.data = img.data();
    image.dim = static_cast<uint8_t>(img.ndim());
    image.periodic = periodic_axes(periodic, img.ndim());
    image.tconstruction = tconstruction;
    image.num_threads = n_threads;
    for (size_t a = 0; a < img.ndim(); ++a) {
        const bool circle = (image.periodic >> a) & 1;
        if (img.shape(a) < (circle ? 2u : 1u)) {
            throw std::invalid_argument(
                "axis " + std::to_string(a) + " has length " + std::to_string(img.shape(a)) +
                (circle ? "; a periodic axis needs length at least 2"
                        : "; every axis must be non-empty"));
        }
        image.shape[a] = img.shape(a);
        image.stride[a] = img.stride(a);
    }
    return image;
}

std::vector<double> to_vector(const Grid1D &values) {
    return std::vector<double>(values.data(), values.data() + values.shape(0));
}

template <typename Input>
nb::object eulerCurve(StridedInput<Input> img, Grid1D grid, bool average, bool tconstruction,
                      nb::handle periodic, int n_threads) {
    EulerImage<Input> image = euler_image(img, tconstruction, periodic, n_threads);
    const std::vector<double> at = to_vector(grid);
    const std::vector<double> curve = without_gil([&](cubicalripser::Interrupt *interrupt) {
        image.interrupt = interrupt;
        return euler_curve(image, at, average);
    });
    double *data = new double[curve.size()];
    std::copy(curve.begin(), curve.end(), data);
    nb::capsule owner(data, [](void *p) noexcept { delete[] static_cast<double *>(p); });
    const size_t shape[1] = {curve.size()};
    return nb::cast(nb::ndarray<nb::numpy, double, nb::ndim<1>>(data, 1, shape, owner));
}

template <typename Input>
nb::object eulerGradient(StridedInput<Input> img, Grid1D grid, Grid1D weight, bool tconstruction,
                         nb::handle periodic, int n_threads) {
    EulerImage<Input> image = euler_image(img, tconstruction, periodic, n_threads);
    const std::vector<double> at = to_vector(grid), by = to_vector(weight);
    double *data = new double[img.size()];
    nb::capsule owner(data, [](void *p) noexcept { delete[] static_cast<double *>(p); });
    without_gil([&](cubicalripser::Interrupt *interrupt) {
        image.interrupt = interrupt;
        euler_gradient(image, at, by, data);
        return true;
    });
    return nb::cast(nb::ndarray<nb::numpy, double>(data, img.ndim(), image.shape, owner));
}

nb::object bettiNumbers(StridedInput<uint8_t> masks, int spatial_dims,
                        bool tconstruction, int maxdim, int n_threads) {
    if (spatial_dims < 1 || spatial_dims > 4) {
        throw std::invalid_argument("spatial_dims must be an integer from 1 to 4");
    }
    const size_t ndim = masks.ndim();
    if (ndim < static_cast<size_t>(spatial_dims) ||
        ndim > static_cast<size_t>(spatial_dims) + 2u) {
        throw std::invalid_argument(
            "expected spatial_dims axes plus optional batch and channel axes");
    }
    if (maxdim < 0) {
        throw std::invalid_argument("maxdim must be non-negative");
    }
    const size_t lead = ndim - static_cast<size_t>(spatial_dims);
    BinaryMaskBatch batch;
    batch.data = masks.data();
    batch.leading_dim = static_cast<uint8_t>(lead);
    for (size_t i = 0; i < lead; ++i) {
        batch.leading_shape[i] = masks.shape(i);
        batch.leading_stride[i] = masks.stride(i);
    }
    batch.spatial_dim = static_cast<uint8_t>(spatial_dims);
    for (int a = 0; a < spatial_dims; ++a) {
        const size_t len = masks.shape(lead + static_cast<size_t>(a));
        if (len == 0u) {
            throw std::invalid_argument("spatial axes must be nonempty");
        }
        batch.shape[a] = len;
        batch.stride[a] = masks.stride(lead + static_cast<size_t>(a));
    }
    batch.tconstruction = tconstruction;
    batch.maxdim = maxdim;
    batch.num_threads = n_threads;

    const size_t degrees =
        static_cast<size_t>(betti_degree_count(spatial_dims, maxdim));
    size_t out_shape[3] = {1u, 1u, 1u};
    size_t out_elems = degrees;
    for (size_t i = 0; i < lead; ++i) {
        out_shape[i] = batch.leading_shape[i];
        if (out_elems != 0u && out_shape[i] > std::numeric_limits<size_t>::max() / out_elems) {
            throw std::length_error("bettiNumbers output size overflows size_t");
        }
        out_elems *= out_shape[i];
    }
    out_shape[lead] = degrees;

    int64_t *data = new int64_t[out_elems ? out_elems : 1u];
    nb::capsule owner(data, [](void *p) noexcept { delete[] static_cast<int64_t *>(p); });
    if (out_elems > 0u) {
        without_gil([&](cubicalripser::Interrupt *interrupt) {
            batch.interrupt = interrupt;
            compute_betti_numbers(batch, data);
            return true;
        });
    }
    return nb::cast(nb::ndarray<nb::numpy, int64_t>(data, lead + 1u, out_shape, owner));
}

unsigned long main_thread = 0;

} // namespace

void remember_main_thread() {
    main_thread = nb::cast<unsigned long>(
        nb::module_::import_("threading").attr("main_thread")().attr("ident"));
}

bool on_main_thread() { return PyThread_get_thread_ident() == main_thread; }

NB_MODULE(_cripser, m) {
    remember_main_thread();
    m.doc() = "Persistent homology of cubical complexes (CubicalRipser)";

    const auto def_computePH = [&m](const char *name, auto function, auto arr, const char *doc) {
        m.def(name, function, doc,
              arr, nb::arg("maxdim") = 3, nb::arg("top_dim") = false,
              nb::arg("embedded") = false, nb::arg("location") = "yes",
              nb::arg("representatives") = false, nb::arg("n_threads") = 0,
              nb::arg("threshold") = DBL_MAX, nb::arg("periodic") = false,
              nb::arg("critical") = true, nb::arg("coeff") = 2,
              nb::arg("inf_cutoff") = false);
    };
    // Match float32 and the integer types of images exactly: the grid copy
    // widens them, without an array of doubles before it. Keep the double
    // overload as the only conversion target.
    const char *v = "Compute Persistent Homology (V-construction)";
    const char *t = "Compute Persistent Homology (T-construction)";
    const auto def_exact = [&](auto value) {
        using Input = decltype(value);
        def_computePH("computePH", &computePH_construction<false, Input>, nb::arg("arr").noconvert(), v);
        def_computePH("computePH_T", &computePH_construction<true, Input>, nb::arg("arr").noconvert(), t);
    };
    def_exact(float{});
    def_exact(uint8_t{});
    def_exact(int16_t{});
    def_exact(uint16_t{});
    def_exact(int32_t{});
    def_computePH("computePH", &computePH_construction<false, double>, nb::arg("arr"), v);
    def_computePH("computePH_T", &computePH_construction<true, double>, nb::arg("arr"), t);

    bind_zigzag(m);

    const auto def_euler = [&m](auto curve, auto gradient, auto arr) {
        m.def("eulerCurve", curve, "Euler characteristic curve of an image",
              arr, nb::arg("grid"), nb::arg("average") = true, nb::arg("tconstruction") = false,
              nb::arg("periodic") = false, nb::arg("n_threads") = 0);
        m.def("eulerGradient", gradient, "Derivative of a weighted sum of an averaged Euler curve",
              arr, nb::arg("grid"), nb::arg("weight"), nb::arg("tconstruction") = false,
              nb::arg("periodic") = false, nb::arg("n_threads") = 0);
    };
    def_euler(&eulerCurve<float>, &eulerGradient<float>, nb::arg("arr").noconvert());
    def_euler(&eulerCurve<double>, &eulerGradient<double>, nb::arg("arr"));

    m.def("bettiNumbers", &bettiNumbers,
          "Betti numbers of binary masks with at most three non-singleton spatial axes",
          nb::arg("masks").noconvert(), nb::arg("spatial_dims") = 2,
          nb::arg("tconstruction") = true, nb::arg("maxdim") = 2,
          nb::arg("n_threads") = 0);

#ifdef VERSION_INFO
    m.attr("__version__") = VERSION_INFO;
#else
    m.attr("__version__") = "dev";
#endif
    m.attr("_source_digest") = CRIPSER_SOURCE_DIGEST;
}
