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

#include "cubicalripser_pybind.h"
#include "zigzag_pybind.h"

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

namespace nb = nanobind;

// computePH of one construction, as bound in the module.
template <bool TConstruction>
nb::object computePH_construction(
    nb::ndarray<const double, nb::any_contig> img, int maxdim, bool top_dim,
    bool embedded, const std::string &location, bool representatives,
    int n_threads, double threshold, nb::handle periodic)
{
    return computePH(TConstruction, std::move(img), maxdim, top_dim, embedded,
                     location, representatives, n_threads, threshold, periodic);
}

NB_MODULE(_cripser, m) {
    m.doc() =
        "Cubical Ripser plugin\n"
        "-----------------------\n"
        ".. currentmodule:: cripser\n"
        ".. autosummary::\n"
        "   :toctree: _generate\n"
        "   add\n"
        "   subtract\n";

    const auto def_computePH = [&m](const char *name, auto function, const char *doc) {
        m.def(name, function, doc,
              nb::arg("arr"), nb::arg("maxdim") = 3, nb::arg("top_dim") = false,
              nb::arg("embedded") = false, nb::arg("location") = "yes",
              nb::arg("representatives") = false, nb::arg("n_threads") = 1,
              nb::arg("threshold") = DBL_MAX, nb::arg("periodic") = false);
    };
    def_computePH("computePH", &computePH_construction<false>,
                  "Compute Persistent Homology (V-construction)");
    def_computePH("computePH_T", &computePH_construction<true>,
                  "Compute Persistent Homology (T-construction)");

    m.def("computeZigzag", &computeZigzag, "Compute zigzag persistence of a mask sequence",
          nb::arg("masks"), nb::arg("tconstruction") = false,
          nb::arg("union_connect") = false, nb::arg("maxdim") = 3,
          nb::arg("exhaustive") = true);

#ifdef VERSION_INFO
    m.attr("__version__") = VERSION_INFO;
#else
    m.attr("__version__") = "dev";
#endif
}
