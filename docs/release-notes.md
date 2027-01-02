# Release notes

[Manual](README.md) · [Installation](installation.md) · [Benchmarks](benchmarks.md)

## Unreleased

The following changes are planned for 0.2.0.

**New**

- `compute_ph(..., representatives="array")` returns
  [representative cycles](cycles.md) as zero-copy `int32` NumPy array views
  into one contiguous buffer.
- [Reproducible experiments](../demo/benchmarks/README.md) include offline
  checks for intervals and gradients, training steps with cached targets
  and a comparison on fixed CT predictions.

**Changed**

- [`top_dim=True`](concepts.md#top-dimensional-shortcut) on 2D input returns the
  H₁ rows of the ordinary computation in the same order and accepts axes longer
  than 32760; [`betti_numbers`](python-api.md#betti-numbers-of-a-mask) accepts
  3D masks with axes longer than 32760.

**Fixed**

- [Building from source](installation.md#build-from-source) on MSVC now enables
  conforming lambda support (`/Zc:lambda`) to avoid compilation errors.

**Faster**, with the same output ([benchmarks](benchmarks.md#development-comparison))

- 1D input without periodic axes, 2D input with
  [`top_dim=True`](concepts.md#top-dimensional-shortcut), and 1D and 2D input
  with [`embedded=True`](concepts.md#alexander-duality-and-embedding) take less
  time and memory.
- Large 2D, 3D and 4D computations take less memory and build the output table
  in parallel, and 4D [V-construction](concepts.md#v-and-t-constructions)
  computations take less time and memory.
- [`betti_numbers`](python-api.md#betti-numbers-of-a-mask) and target counting in
  [`TopologicalLoss`](torch.md#a-target-for-each-image) take less time and memory.
- [`wasserstein_distance`](torch.md#wasserstein-distance) and
  [`WassersteinLoss`](torch.md#wasserstein-loss) differentiate only the matched
  pairs on large diagrams, reducing backward time and retained autograd memory.
- [Vectorizations and summary curves](analysis.md#which-vectorization)
  (`persistence_image`, `persistence_landscape`, `create_PH_histogram_volume`,
  `betti_curve`, `persistence_statistics`, `fit_persistence_image`, `fit_curves`)
  take less time and memory on large diagrams, and differentiable persistence
  images retain less autograd memory.
- [Representative cycles](cycles.md) (`representatives=True` and
  `representatives="array"`) take less time and memory, especially on 4D input.
- [Zigzag persistence](zigzag.md) (`compute_zigzag`) takes less time and
  memory, especially on noisy sequences and with `maxdim=0`.

## v0.1.1

**New**

- [`cripser.torch`](torch.md): batches with gradients, also on Apple MPS, and the
  losses `TopologicalLoss`, `LandscapeLoss`, `WassersteinLoss` and `TotalPersistenceLoss`.
- [Vectorizations](analysis.md#which-vectorization): `persistence_statistics`,
  `betti_curve`, `persistence_landscape`, `euler_curve` and `euler_transform`.
  `fit_persistence_image` and `fit_curves` choose common settings for a dataset.
- Plots: [`plot_features`](analysis.md#features-on-the-image), `plot_barcode`,
  `plot_curves` and `plot_persistence_image`.
- [`compute_ph_batch`](python-api.md#several-arrays),
  [`betti_numbers`](python-api.md#betti-numbers-of-a-mask) and
  [`select_pairs`](analysis.md#select-intervals).
- [C API](c-api.md), command-line programs [without Python](cli.md), and wheels for
  Linux ARM64.
- `compute_zigzag` takes [`coeff`](zigzag.md#coefficient-fields), and
  `compute_ph_torch` takes `threshold`.
- `apply_transform` and `preprocess_image` take
  [`background`](io.md#preprocessing); `background=np.inf` keeps loops that the default can hide.
- `create_PH_histogram_volume` takes `stride`, `weight_power` and one `location` for
  each dimension.
- `compute_ph` accepts boolean arrays, and Ctrl-C stops it.

**Changed**

- `persistence_image`: omitted ranges hold every finite interval, and an omitted
  `sigma` follows the ranges. The old defaults were `quantile_range=(0.1, 0.9)` and
  `sigma=1.0`.
- `create_PH_histogram_volume`: infinite intervals written as ±`DBL_MAX` are not
  counted, omitted ranges come from `homology_dims` only, and a tensor gives a tensor.
- `load_image` keeps the values of 16-bit, 32-bit and float images, which were
  clipped to 0–255, and reads every page of a TIFF file.
- `load_series` orders files by the numbers in their names.
- `save_image` writes `uint16` as 16 bits to PNG and TIFF, and rejects values that a
  `.raw` file cannot hold.
- `plot_diagrams` gives each dimension a fixed color. `plot_cycle` and `plot_cycles`
  show the image as `imshow` does.
- `to_gudhi_diagrams` and `to_gudhi_persistence` give births at minus infinity as `-np.inf`.
- In a source checkout, `import cripser` fails if the extension was built from
  other sources: [rebuild it](installation.md#build-from-source).

**Fixed**

- `compute_ph_torch(..., embedded=True)` returned gradients with the wrong sign.
- `wasserstein_distance` could choose a wrong matching when values or lifetimes were
  below about 1e-6.
- With `embedded=True`, `finite_lifetimes` returned huge values, and
  `wasserstein_distance` and `plot_diagrams` failed.
- Gradients of `persistence_image` could be NaN or infinite.
- `plot_cycles` drew cycles of the T-construction half a pixel off.
- 4D shapes too large for the grid are rejected before memory is allocated.

**Faster**, with the same output ([benchmarks](benchmarks.md))

- 3D and 4D input, also with periodic axes or `top_dim=True`; large 2D images;
  `representatives=True`; `compute_zigzag` with `maxdim`; `persistence_image`;
  `create_PH_histogram_volume`.
- Integer and float32 arrays need less memory. Lightly smoothed large 2D images can
  need more.

## v0.1.0

- New: `coeff=p` (CLI `--coeff p`) computes over F_p for a prime p.
  [Coefficient fields](concepts.md#coefficient-fields)
- Changed: every core is used by default. Pass `n_threads=1` when processing several
  inputs in parallel. [Parallelism](python-api.md#parallelism)
- Changed: NaN raises `ValueError`; it gave wrong pairs. Use `np.inf` to leave values
  out. [Missing values](concepts.md#missing-values)
- Changed: an error in a worker thread is raised by the call; it ended the program.
- Faster, with the same output: 3D and 4D input is computed
  [from its critical cells](cli.md#computation-from-critical-cells) (`critical=False`
  selects the previous computation), and 2D input takes less time and memory.
- Fixed: arrays with a first axis of length 1 could be read in the wrong memory order.
- Fixed: 1D input with `embedded=True`, a threshold of `-inf`, `top_dim=True` with
  infinite values, and `representatives=True` with zeros of both signs.

## v0.0.39

- New: [periodic axes](concepts.md#periodic-boundaries), `periodic=True` (CLI `--periodic`).
- New: `python -m demo.compare gudhi` and `python -m demo.compare software`
  [compare implementations](related-software.md).
- Changed: `compute_ph` rejects a negative `maxdim` and a `filtration` other than
  `"V"` or `"T"`.
- Changed: `load_perseus` rejects truncated files.
- Changed: `load_dipha_complex` has `transpose_to_numpy=True` by default.
- Changed: one extension module computes both constructions. After a build in place,
  delete the old `cripser/tcripser*.so` or `.pyd`.
- Changed: source builds need CMake 3.26. The license is given as `LGPL-3.0-or-later`.
- Changed, CLI: `--print` prints the final pairs with input coordinates, `--threshold inf`
  means no threshold, malformed numbers are errors, and `--vector-working-column`,
  `--explicit-clearing` and `--no-explicit-clearing` are removed.
- Fixed: 2D input of shape `(1, n)` or `(n, 1)` under the V-construction, `maxdim` of
  256 or more, and reductions with more than a million additions in a column.
- Fixed: DIPHA files with 2 to 4 axes were read in the wrong axis order.
- Fixed: DICOM files with compressed or big-endian pixels, or with a rescale slope,
  were misread. Export rounds and checks the values.
- Fixed: `wasserstein_distance` for lists of Python floats and for close intervals.
- Fixed: `import cripser` works on Python 3.9, and loads PyTorch and POT only when needed.
- Fixed: `plot_diagrams` returns its axis, `persistence_image` accepts tensors without
  ranges, and geodesic transforms accept an image that is all foreground.
- Fixed: the command-line programs build on Windows and read padded NumPy headers.

## v0.0.38

- New: `threshold` argument of `compute_ph` and `computePH`.
- Faster: 3D and 4D input.

## v0.0.37

- New: [zigzag persistence](zigzag.md), `compute_zigzag`.
- New: `cripser.datasets` with [synthetic arrays](python-api.md#synthetic-arrays) and
  [downloaded volumes](python-api.md#downloaded-volumes).
- New: `top_dim` supports the T-construction and 4D input.
- Changed: locations outside the input are `-1` in every coordinate column.
- Changed, CLI: malformed files are errors, and `--algorithm compute_pairs`,
  `--coface-table` and `--no-coface-table` are removed.
- Fixed: with tied values, a location could lie outside its cell.
- Fixed: `top_dim` returned wrong pairs for the V-construction.
- Fixed: CLI `--threshold` applies to every dimension.
- Fixed: every component separated by infinite values is reported as essential.
- Fixed: `group_by_dim` and `plot_diagrams` accept 4D output.
- Faster: 3D and 4D input.

## v0.0.36

- New: `n_threads` (CLI `--threads`). The computation releases the GIL.
- Fixed: 3D and 4D input with an axis longer than 32767 crashed; it raises `ValueError`.
- Fixed: the birth of a single voxel in 3D and 4D.

## Earlier versions

- **v0.0.35**: representative cycles.
- **v0.0.34**: one wheel for Python 3.12 and later. Python 3.8 is no longer supported.
- **v0.0.31**: new module structure.
- **v0.0.30**: faster, with a better cache.
- **v0.0.24**: the repository `CubicalRipser_3dim` is renamed to `CubicalRipser`.
- **v0.0.23**: PyTorch integration.
- **v0.0.22**: birth coordinates of the T-construction match GUDHI better.
- **v0.0.19**: 4D input.
- **v0.0.15**: Fortran-ordered arrays, which gave incorrect results before.
- **v0.0.8**: fixed a memory leak in the Python bindings (reported by Nicholas Byrne).
- **v0.0.7**: faster.
- **v0.0.6**: new definition of [birth and death locations](concepts.md#creator-and-destroyer-cells).
- **Up to v0.0.5**, compared with the
  [original version](https://github.com/CubicalRipser/CubicalRipser_3dim): faster with
  less memory, larger inputs, both constructions, Alexander duality for the top
  dimension, birth and death locations, and easier use from Python.
