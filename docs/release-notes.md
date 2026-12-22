# Release notes

[Manual](README.md) · [Installation](installation.md)

- **Unreleased**
  - Build the two [command-line programs](cli.md) without Python with `-DBUILD_PYTHON=OFF`. Add `-DBUILD_C_API=ON` to install the [C header and shared library](c-api.md). The native and wheel workflows now include Linux ARM64.
  - [C API v1](c-api.md) exposes an ABI query, option initialization and error codes. Use `CRIPSER_NO_LOCATIONS` for three-column output. `cripser_compute_ph_f32` accepts float32 buffers and returns double-precision rows.
  - Contiguous float32 arrays in Python and PyTorch now widen during the grid copy, saving one temporary float64 array. [Shape checks](python-api.md#input-shape-and-memory-layout) reject oversized 4D grid offsets before allocation.
  - [`cripser.torch`](torch.md) exposes differentiable PH and `TopologicalLoss` for batches of 2D and 3D probability maps. Choose a reduction, limit native PH workers or supply a reusable [thread pool](torch.md#choosing-the-number-of-workers). [`compute_ph_batch`](torch.md#independent-batches) returns one differentiable table per input for 1D–4D data. Apple MPS supports forward and backward with float32 output. The existing PyTorch functions remain available at the top level.
  - **Gradient correction** for `compute_ph_torch(..., embedded=True)`. Backward now accounts for the negated input in both V and T, including the top dimension. Earlier versions routed these gradients with the opposite sign. Forward tables and ordinary unembedded gradients are unchanged.
  - **`wasserstein_distance` correction** for small values. For two nonempty diagrams, the matching could be wrong when costs were small in absolute terms or next to the largest one: `[[0, 2e-9]]` and `[[0, 1e-9]]` gave 1.58e-9 in one order and 1e-9 in the other. This affected diagrams with all values, or all lifetimes, below about 1e-6 (1e-5 with 1,000 points), and long intervals repeated up to differences of that size. The distances and gradients now follow the optimal matching. Other distances agree with earlier versions to rounding error. Where several matchings are optimal, the gradient can follow a different one. 512 against 512 points take about 5% longer with gradients (29.4 instead of 27.8 ms). [Wasserstein distance](torch.md#wasserstein-distance)
  - `compute_zigzag` takes `coeff=p` for coefficients in F_p (a prime p below 2³¹; default 2). Only the H₁ intervals of sequences with three spatial axes can depend on p, and the reduction carries coefficients only in the two passes that give them; the results over F₂ are unchanged. With three spatial axes, F₃ took 3% longer than F₂ on smooth masks and 15–20% longer on noisy ones. [Coefficient fields](zigzag.md#coefficient-fields)
  - `compute_zigzag` with `maxdim` below the highest dimension was slower than the full computation, because its first reduction ran without clearing: on 16 smooth frames of 64³, `maxdim=0` took 74.6 s and `maxdim=1` 4.6 s, against 0.9 s for every dimension. The higher dimensions are now reduced as well, only for clearing, and both take 0.9 s; on 12 noisy frames of 40³, 60.9 s and 4.0 s became 3.1 s and 2.9 s. The intervals are unchanged. [Method and cost](zigzag.md#method-and-cost)
- **v0.1.0**
  - `coeff=p` (CLI `--coeff p`) computes with coefficients in F_p for a prime p below 2³¹; the default stays 2, and nothing changes over F₂. Only 3D and 4D input can depend on p: H₁, also H₂ in 4D, and H₁ to H_(d−1) on the 3- and 4-torus. It is computed as over F₂, from its critical cells on every core by default (`top_dim=True` on the 3- and 4-torus computes in full), and `representatives=True` is not available. [Coefficient fields](concepts.md#coefficient-fields)

    | 24 cores | F₂ | F₃ | F₃, `critical=False` |
    | --- | --- | --- | --- |
    | bonsai 128³ (V) | 0.19 s, 0.09 GiB | 0.19 s, 0.09 GiB | 1.3 s, 0.33 GiB |
    | bonsai 256³ (V) | 0.73 s, 0.56 GiB | 0.74 s, 0.56 GiB | 11 s, 2.35 GiB |
    | uniform noise 160³ (V) | 3.2 s, 0.47 GiB | 3.3 s, 0.53 GiB | 12 s, 1.37 GiB |
    | uniform noise 36⁴ (V) | 2.3 s, 0.72 GiB | 2.6 s, 0.98 GiB | 73 s, 3.40 GiB |
    | uniform noise 36⁴ (T) | 2.0 s, 0.38 GiB | 2.1 s, 0.46 GiB | 28 s, 2.09 GiB |

    The reduction is slower over F_p where it takes much of the time, as for H₁ of 4D noise. The reduced columns keep a coefficient in 1 byte for p < 2⁸, 2 for p < 2¹⁶ and 4 otherwise, so a larger p can take more memory: on 160³ noise (V), p = 2³¹ − 1 took 3.3 s and 0.65 GiB.
  - 3D and 4D input is computed from its critical cells, on every core by default. Pairs, values, locations and their order are unchanged. `critical=False` (CLI `--no-critical`, or `CRIPSER_CRITICAL=0`) selects the previous computation. [Computation from critical cells](cli.md#computation-from-critical-cells)

    | Input, 24 cores | Before | Now |
    | --- | --- | --- |
    | bonsai 128³ | 1.2 s | 0.12 s |
    | bonsai 256³ | 10.4 s, 2.0 GB | 0.56–0.70 s, 0.57 GB |
    | 512³ volumes | 90–108 s, 15–16 GB | 3.2–3.9 s, 4.2 GB |

    Every 3D/4D input measured (128³–512³) took 2.1–33 times less time and a half to a quarter of the memory. On one thread most inputs are also faster, but some are slower:

    | Input, one thread | Before | Now |
    | --- | --- | --- |
    | 512³ volumes | 90–108 s | 20–25 s |
    | H₀ of uniform noise, 80³ | 72–84 ms | 140–167 ms |
    | H₀ of uniform noise, 192³ | 2.1 s | 3.0–3.2 s |
    | Repeating pattern of four values, 192³, V | 3.0 s | 7.8 s |
    | Same pattern, H₀ only, T | 1.2 s | 3.6 s |
  - The default worker count is every core (`n_threads=0`, CLI `--threads 0`; `CRIPSER_NUM_THREADS` limits it). Previously it was 1. Pass `n_threads=1` when processing several inputs in parallel. `compute_ph_torch` accepts `n_threads` and `critical`. [Parallelism](python-api.md#parallelism)
  - 1D and 2D input is faster and uses less memory: one scan pairs most cells before anything is sorted. Results are unchanged.

    | 4096 × 4096, one thread | Before | Now |
    | --- | --- | --- |
    | Gaussian random field | 3.6 s, 3,071 MiB | 0.6 s, 302 MiB |
    | Uniform noise | 4.4 s, 3,071 MiB | 1.9 s, 765 MiB |
    | Copy of a C-ordered 2D input¹ | 165 ms | 45 ms |

    ¹ Without `embedded`, `top_dim` or `representatives`.
  - An input with a NaN value raises a `ValueError` that gives its index; the CLI programs exit with an error. Previously NaN gave wrong pairs, and some 3D/4D inputs ran until memory was exhausted. Use `np.inf` to leave values out (`-np.inf` with `embedded=True`). [Missing values](concepts.md#missing-values)
  - When a worker thread cannot be started, the calling thread does its work, and an error in any worker, such as running out of memory, is raised by the call. Previously the program ended when a thread could not be started, or on an error in the H₀ or H₁ thread of 2D input.
  - Fix: `representatives=True` failed with “direct homology reduction did not reproduce a persistence interval” when an endpoint was zero with different signs, as with `embedded=True` and a threshold of 0. [Representative cycles](cycles.md#compute-and-select-cycles)
  - Fix: 1D input with `embedded=True` gave only `[0, -DBL_MAX, inf]`, whatever its values. It now gives the pairs dual to those without `embedded`. [Alexander duality](concepts.md#alexander-duality-and-embedding)
  - Fix: a threshold of `-inf` gives no pairs, also with `embedded=True`. Previously 2D input reported H₁ classes born at `-inf`. With `top_dim=True`, `embedded=True` and exactly one axis that is not periodic, a class born at `-DBL_MAX` is no longer reported under a threshold of `-inf` or `-DBL_MAX`. Other thresholds give the same output as before.
  - Fix: with `top_dim=True`, an input with `-inf` or `-DBL_MAX` (`+inf` or `DBL_MAX` with `embedded=True`) could lose classes born at those values, or report classes born at `-inf` as born at `-DBL_MAX`. Such input is now computed in full and the top dimension kept. [Top-dimensional shortcut](concepts.md#top-dimensional-shortcut)
  - Fix: an array with a first axis of length 1 could be read in the wrong memory order, giving wrong pairs or locations without an error. Examples are a one-channel image with its channel axis moved to the front (`np.moveaxis`, torch’s `permute(2, 0, 1)`) and `np.asfortranarray(a)[None]`.
- **v0.0.39**
  - Both CLI programs build on 64-bit Windows with native-size NPY dimensions. They read padded NumPy v1 and v2 headers correctly and report truncated NPY data before computing a diagram.
  - DICOM export rounds calibrated values to the nearest stored pixel and checks the reference image’s signed or unsigned range before writing a series. Each exported slice receives its own SOP Instance UID. [DICOM output](io.md#images-and-slice-stacks)
  - The Python CLI helper reads Perseus and DIPHA files with the same axis conventions as `cripser.load_image`. CSV output preserves float64 endpoints and labels the three GUDHI columns correctly. Batch runs honor the selected construction, backend and preprocessing, and keep the original NumPy files. [Python CLI helper](cli.md#python-helper-script)
  - Geodesic transforms also work when the foreground fills the entire image. Previously, the result from scikit-fmm raised an `AttributeError` for this case.
  - On macOS, a source build uses Python’s configured architectures and deployment target by default. A universal2 Python can now produce a wheel containing both arm64 and x86_64 code when `ARCHFLAGS` is unset.
  - From a source checkout, `python -m demo.compare gudhi` runs the detailed GUDHI benchmark. `python -m demo.compare software` compares installed implementations and writes a Markdown report. Both commands now fetch the bonsai volume when a requested `sample/bonsai128.npy` or `sample/bonsai256.npy` is missing. [Comparison guide](related-software.md)
  - DICOM readers now decode the declared transfer syntax and apply the modality LUT or rescale slope and intercept, including shared and per-frame rescaling in enhanced images. Previous versions could misread compressed or big-endian pixels and omit the rescale slope, changing the shape or filtration values. [DICOM input](io.md#images-and-slice-stacks)
  - Package metadata identifies the license as `LGPL-3.0-or-later`. The source archive and wheels include the LGPL and incorporated GPL texts. Manual links in the PyPI description open on GitHub.
  - `load_perseus` and `load_image` now raise `ValueError` for missing or negative axis lengths and truncated Perseus data. Previously, missing values at the end were filled with the replacement for `-1`, which could introduce spurious persistence intervals.
  - `wasserstein_distance` now reads lists and tuples of Python floats at float64 precision. Previously, the default PyTorch float32 conversion could round distinct intervals to the same endpoints and give distance zero.
  - `wasserstein_distance` computes distances between closely spaced bars at large coordinate offsets and returns zero gradients for identical diagrams. Results use the inputs’ common device and promoted dtype (at least float32). An empty diagram needs only linear time and memory. The transport order `p` must be finite. Distances and first derivatives at extreme scales can retain a small interval’s contribution in a diagram with a much larger interval. If the matching cannot be verified and a positive transport cost has rounded to zero or infinity, the function raises `FloatingPointError`.
  - `import cripser` works on Python 3.9 and loads PyTorch and POT on first access to a function that needs them.
  - The dedicated 2D computation uses less memory. On a 2000 × 2000 random image, median peak RSS fell from 1,111 to 1,035 MiB for V and from 1,082 to 1,029 MiB for T during the cleanup.
  - `persistence_image` can estimate its birth and lifetime ranges from a PyTorch tensor with the default PyTorch dtype. When computing float32 or float64 images without gradients it reuses the Gaussian kernel buffer. On bonsai128, peak RSS for a 32 × 32 float64 image fell from 1,184 to 531 MiB.
  - Both CLI executables reject malformed numeric arguments such as `--maxdim 0.9` or `--threshold 2e`. Previously they used the numeric prefix and continued the computation.
  - The CLI reports the computation method as `link_find` or `top_dim`. The help for each executable describes its own invocation and the 1D/2D thread setting.
  - The general reduction now finishes columns that require more than a million additions. Large grids and column counts that exceed the internal index limits raise an error. The Python output table can address more than 2³¹ entries.
  - Source builds require CMake 3.26 or newer and link the standard threading library. Single-configuration CMake builds default to Release. Wheel builds now package the extension from the requested configuration even when the build directory also contains a Debug or older extension.
  - New `periodic` argument of `compute_ph`, `computePH` and `compute_ph_torch`, and CLI option `--periodic`: [computation on a torus](concepts.md#periodic-boundaries), with the two ends of every axis (or, in Python, of selected axes) identified. When every axis is periodic, `maxdim` can reach the number of axes. `top_dim` computes the top dimension by the duality of the torus, and `embedded` pads only the axes that are not periodic.
  - Fix: under the V-construction, 2D input of shape `(1, n)` or `(n, 1)` reported every pixel as an essential H₀ class, and `representatives=True` raised `RuntimeError`. It now gives the pairs of the same values as 1D input.
  - Fix: `load_dipha_complex` (and `load_image` for `.complex` files) read the values in the wrong axis order for 2D–4D input, so `save_image` followed by `load_image` scrambled the array; `save_dipha_complex` wrote 4D arrays in that order too. Both now use the order of the CLI and of DIPHA (first axis fastest) for every number of axes. `transpose_to_numpy` now defaults to `True`.
  - Fix: CLI `--algorithm link_find` given after `--top_dim` turned the top-dimension shortcut off.
  - Fix: `maxdim` of 256 or more (modulo 256) computed too few dimensions, for example only H₀ for `maxdim=256`; it is now bounded by the input's dimensions. A negative `maxdim`, which computed every dimension, raises `ValueError` (CLI: exits with an error).
  - CLI `--print` prints the pairs after the computation, in the order of the output file and with its input-array locations (`-1` outside the input). Previously they were printed while being computed, with internal grid coordinates (shifted with `--embedded` and `--top_dim`, `4294967295` for a missing destroyer); for 2D input, H₀ and H₁ lines could interleave, and dimensions later dropped were printed.
  - `compute_ph` raises `ValueError` for a `filtration` other than `"V"` or `"T"`; it used to compute the V-construction.
  - Removed experimental CLI options `--vector-working-column` and `--explicit-clearing` / `--no-explicit-clearing`; the pivot table is always compressed before clearing, as it was by default.
  - CLI `--threshold` is checked as in Python: `nan` is an error, and `inf` means no threshold (values at `DBL_MAX` no longer enter, and essential deaths are `DBL_MAX` rather than `inf`).
  - One extension module, `cripser._cripser`, computes both constructions; `cripser.tcripser` and the top-level `tcripser` are now Python modules with the same `computePH`. A source tree built in place (`pip install -e .`, `setup.py build_ext --inplace`) keeps the old `cripser/tcripser*.so` (or `.pyd`), which Python imports in place of `cripser/tcripser.py`; delete it.
  - Fix: `plot_diagrams` returns its Matplotlib axis, as documented; it returned `None`.
- **v0.0.38**:
  - Faster 3D and 4D computations: about 15–25% less time for 3D input and about 40–55% less for 4D input, with slightly less memory.
  - New `threshold` argument of `compute_ph` and `computePH`, the counterpart of the CLI `--threshold`: only cells with filtration value below it are computed. Previously the Python API had no threshold.
- **v0.0.37**:
  - New `compute_zigzag` for [zigzag persistence](zigzag.md) of sequences of binary masks (V/T constructions, intersection or union connections).
  - New `cripser.datasets` [generators of synthetic arrays](python-api.md#synthetic-arrays): uniform noise, Gaussian random fields, and distances to a sphere, a torus, or a set of points. The small files under `sample/` were removed; the examples generate their inputs.
  - New `cripser.datasets.fetch` [downloads real volumes](python-api.md#downloaded-volumes) on first use: nine 3D CT, MRI, and simulation volumes (including the bonsai used in the benchmarks) and a 4D fMRI time series. The benchmark driver creates a missing `sample/bonsai128.npy` or `sample/bonsai256.npy` from it.
  - Faster 4D computations (H₁ about 15–25%) and about 5–10% faster 3D computations.
  - Fix: with tied values, creator/destroyer coordinates could point to a voxel outside the creating or destroying cell. They now always lie on that cell; persistence pairs and values are unchanged.
  - Locations outside the input array are now `-1` in every coordinate column, in Python and in CLI CSV/NPY output. This changes the destroyer of an essential class (previously `0`, or `-1` / `4294967295` with `--embedded`) and creators in the embedded boundary padding (previously `-1`, `4294967295` or one past the last index, depending on the output path). Persistence pairs and values are unchanged.
  - `top_dim` now supports the T-construction and 4D input, and its pairs equal those of the ordinary computation in the top dimension. Previously the V-construction shortcut returned different pairs (for a random 30×31 image, 53 H₁ pairs instead of 17), and in Python the T-construction crashed the process and 4D input returned an empty table. In 3D it takes about a quarter to a third of the time and about a quarter of the memory of the previous shortcut.
  - Fix: CLI `--threshold t` now truncates the filtration in every dimension: the output equals that of the computation without a threshold, restricted to classes born below `t`, with deaths at or above `t` reported as `t` and no destroyer. Previously input values above `t` could still destroy classes (for example 2D H₁ deaths above `t`), only one essential H₀ class was reported when the threshold left several components, and with `--embedded` the boundary padding entered at `-t` instead of first. The creator of an essential class of dimension 1 or more is now a voxel with the birth value; previously it was the cell's anchor.
  - Fix: when values at `DBL_MAX` or `inf` separate the input into several components, each is reported as an essential H₀ class; previously only one was.
  - Fix: `group_by_dim` and `plot_diagrams` accept the 11-column output of 4D input; previously they raised `ValueError`.
  - CLI: malformed input files (a dimension outside 1–4, fewer values than the header states, ragged CSV rows, a non-float64 `.npy`) are reported as errors; previously some gave undefined results or crashed. All errors exit with status 1.
  - Removed CLI options: `--algorithm compute_pairs` (it gave wrong T-construction H₀ results) and `--coface-table` / `--no-coface-table`.
- **v0.0.36**:
  - The Python binding now releases the GIL during the computation, so `ThreadPoolExecutor` over many images scales across cores.
  - New `n_threads` argument (`--threads` on the CLI) for intra-computation threading.
  - Fix: 3D/4D inputs with an axis longer than 32767 segfaulted. Such shapes now raise `ValueError`.
  - Fix: a single-voxel 3D/4D input reported `birth = DBL_MAX` instead of the voxel value.
- **v0.0.35**: Added support for computation of cycle representatives (homology cycles) for each persistence interval.
- **v0.0.34**: Switched the Python binding layer from pybind11 to [nanobind](https://github.com/wjakob/nanobind) so a single `cp312-abi3` wheel covers Python 3.12+. **Python 3.8 is dropped** (nanobind requires ≥ 3.9).
- **v0.0.31**: Changed module structure (hopefully, backward compatible)
- **v0.0.30**: Improved cache resulting in large speedup
- **v0.0.24**: Repository renamed from `CubicalRipser_3dim` to `CubicalRipser`.
  - update old remote if needed:
    ```bash
    git remote set-url origin https://github.com/shizuo-kaji/CubicalRipser.git
    ```
- **v0.0.23**: Added torch integration
- **v0.0.22**: Changed birth coordinates for T-construction to better match GUDHI for permanent cycles
- **v0.0.19**: Added support for 4D cubical complexes
- **v0.0.15**: Added support for Fortran-indexed numpy arrays (F_CONTIGUOUS arrays): Up to v0.0.14, C_CONTIGUOUS was assumed, which caused incorrect results for Fortran-indexed arrays.
- **v0.0.8**: Fixed memory leak in Python bindings (pointed out by Nicholas Byrne)
- **v0.0.7**: Speed improvements
- **v0.0.6**: Changed [birth/death location definition](concepts.md#creator-and-destroyer-cells)
- **up to v0.0.5**, differences from the [original version](https://github.com/CubicalRipser/CubicalRipser_3dim):
  - optimized implementation (lower memory footprint and faster on some data)
  - improved Python usability
  - much larger practical input sizes
  - cache control
  - Alexander duality option for highest-degree PH
  - both V and T constructions
  - birth/death location output
