# Python API

[Manual](README.md) · Previous: [Installation](installation.md) · Next: [CLI](cli.md)

## First computation

This example needs no sample files. The zero-valued ring creates a loop that
is filled when the central values enter the filtration at 1.

```python
import numpy as np
import cripser

image = np.ones((7, 7), dtype=np.float64)
image[1:6, 1:6] = 0.0
image[2:5, 2:5] = 1.0

ph = cripser.compute_ph(image, filtration="V", maxdim=1)
print(ph[:, :3])  # dimension, birth, death
h1 = ph[ph[:, 0] == 1]
finite = ph[np.isfinite(ph[:, 2])]
lifetimes = finite[:, 2] - finite[:, 1]
```

`maxdim` is a **homology dimension**, not the number of array axes: use 0 for
components, 1 to include loops, and 2 to include voids in 3D.
For a 4D array, use `maxdim=3` to include H₃.

## Main function

```text
cripser.compute_ph(
    arr, *, filtration="V", maxdim=3, top_dim=False, embedded=False,
    periodic=False, location="yes", representatives=False, n_threads=0,
    threshold=None, inf_cutoff=True, critical=True, coeff=2,
)
```

| Parameter | Meaning |
| --- | --- |
| `arr` | Real-valued or boolean NumPy array with 1–4 axes. The computation uses double precision. |
| `filtration` | `"V"` (default) or `"T"`; see [constructions](concepts.md#v-and-t-constructions). |
| `maxdim` | Highest homology dimension to compute; bounded by the number of axes minus one, or by the number of axes when every axis is periodic. |
| `top_dim` | Return only degree `arr.ndim - 1`, including on a torus. See the [top-dimensional shortcut](concepts.md#top-dimensional-shortcut). |
| `embedded` | Compute with the embedded Alexander-dual convention; changes signs and coordinate interpretation. Periodic axes are not padded. |
| `periodic` | `True` identifies the two ends of every axis, so the array is computed on a torus; a sequence of booleans, one per axis, does so for the selected axes. See [periodic boundaries](concepts.md#periodic-boundaries). |
| `location` | Compatibility argument. The current Python binding always returns coordinate columns, even with `"none"`. |
| `representatives` | If `True` or `"array"`, return `(pairs, cycles)` (as nested lists or `int32` NumPy array views); incompatible with `top_dim=True`. |
| `n_threads` | Requested worker count. The default 0 selects it automatically. In 2D the H₀ and H₁ sweeps can run concurrently even at 1. See [parallelism](#parallelism). |
| `threshold` | Compute only the subcomplex of cells with filtration value below `threshold`, as the CLI [`--threshold`](cli.md#options) does. Classes still alive at `threshold` have death `threshold` and no destroyer. `None` (default) or `np.inf` means no threshold. |
| `inf_cutoff` | Boolean switch: convert deaths ≥ `np.finfo(np.float64).max / 2` to `np.inf`. Set false to keep raw values. |
| `critical` | For ordinary 3D/4D computations, use [critical cells](cli.md#computation-from-critical-cells) when available (default). False selects reduction of every cell, with the matrix reduction on one thread. The output is the same. `CRIPSER_CRITICAL=0` or `1`, read once per process, overrides this setting. |
| `coeff` | Compute with coefficients in F_p for a prime p below 2³¹. Only 3D/4D input can depend on p. Representative cycles require `coeff=2` (the default). See [coefficient fields](concepts.md#coefficient-fields). |

### Input shape and memory layout

- Each axis must be nonempty, and arrays must have 1–4 axes.
- Values must not be NaN; `ValueError` gives the index of a NaN value. Replace
  missing values with `np.inf` (`-np.inf` with `embedded=True`) to leave them
  out of the filtration; see [missing values](concepts.md#missing-values).
- Both C- and Fortran-contiguous arrays are supported. Aligned, native-endian
  arrays of `float64`, `float32`, `uint8`, `int16`, `uint16` and `int32` go
  directly into the grid copy. Other dtypes and noncontiguous views are first
  converted to `float64`, which takes 8 bytes per value more; booleans take 1.
  The computation and the output use `float64` for every dtype, so integers
  beyond ±2⁵³ are rounded. Keep the input unchanged while the calculation is
  running, including from other threads.
- For 3D/4D input, 1D/2D input with `representatives=True` or `"array"`, and
  1D input with a periodic axis, each axis must be at most **32760**. These
  paths use packed 15-bit coordinates and reject larger axes with `ValueError`.
- Other 1D/2D computations, including 2D input with `top_dim=True` or periodic
  axes, use wider coordinate encoding. Their grid can have up to 2³¹ − 2
  vertices, including embedding layers and the extra boundary vertices of
  the T-construction.
- In 4D, the sum of the padded grid strides in elements must fit in a signed
  32-bit offset. With `top_dim=True` the check allows room for either the
  original or the dual grid. A fully periodic top-dimension computation
  supports at most 2³² − 1 vertices.
- A scalar time series is a 1D array. RGB channels, batches, and time axes are
  not inferred: every array axis is treated as a cubical-complex direction.
  Convert color images to scalar values and process independent samples separately.

## Output table

The default return value is a `float64` NumPy array, one row per persistence
interval. Coordinate columns are also stored as floating-point numbers.

| Input | Shape | Columns |
| --- | --- | --- |
| 1D, 2D, or 3D | `(n_pairs, 9)` | `dim, birth, death, x1, y1, z1, x2, y2, z2` |
| 4D | `(n_pairs, 11)` | `dim, birth, death, x1, y1, z1, w1, x2, y2, z2, w2` |

Coordinates are zero-based and follow NumPy axis order. For a valid location
on a 1D or 2D array, unused coordinates are zero. A missing location is `-1`
in every column of that endpoint. For example, a class still alive at a
finite `threshold` has death equal to that cutoff and no destroyer. With
the default settings, essential deaths are `np.inf`. Use
`cripser.finite_lifetimes(ph)` to exclude infinite endpoints, including
the boundary births of the embedded construction. See
[output semantics](concepts.md) for details, including the embedded convention.

```python
np.save("ph.npy", ph)
np.savetxt("ph.csv", ph, delimiter=",")
```

With `representatives=True` or `representatives="array"`, `cycles[i]` in the
returned `(pairs, cycles)` is matched to `pairs[i]` by dimension, birth and
death. Repeated intervals can have different spatial locations. See
[representative cycles](cycles.md).

## Several arrays

```python
rng = np.random.default_rng(0)
images = [rng.random((64, 64)) for _ in range(100)]
tables = cripser.compute_ph_batch(images, maxdim=1)
```

`compute_ph_batch` returns the list `[compute_ph(a, maxdim=1) for a in images]`, and
computes several arrays at the same time. `images` can be any iterable, of arrays
with different shapes, or one array with the images along its first axis.

See [examples of batch timings](benchmarks.md#several-arrays).

`n_jobs` is the number of arrays to compute at a time, by default the number of
cores (at most `CRIPSER_NUM_THREADS`). Each needs memory for its own grid, so set a
smaller number for large volumes. By default the available workers are
divided among the jobs, with at least one per job. Set `n_threads` to
override the number of workers per array. For tensors
with gradients, use [`cripser.torch.compute_ph_batch`](torch.md#independent-batches).

## Betti numbers of a mask

```python
ring = np.pad(np.pad(np.zeros((3, 3)), 1, constant_values=1), 1)
print(cripser.betti_numbers(ring))  # [1 1]: one component, one hole
```

`betti_numbers` takes one array with 1–4 nonempty axes. Nonzero entries
form the foreground. It returns one count per degree from 0 through
`mask.ndim - 1`, for example components, tunnels and voids for a
volume. Diagonal neighbors are connected by default (`filtration="T"`).
Use `filtration="V"` for face neighbors only. With at most three axes
longer than one, the direct mask computation has no 32760 axis limit.
For independent batches of masks, see
[`cripser.torch.betti_numbers`](torch.md#a-target-for-each-image).

## Low-level bindings

The Python entry points share the following options.

| Option | NumPy `compute_ph` | Native `computePH` / `computePH_T` | PyTorch `compute_ph_torch` |
| --- | --- | --- | --- |
| Construction | `filtration="V"` or `"T"` | Choose `computePH` for V or `computePH_T` for T | `filtration="V"` or `"T"` |
| `maxdim`, `top_dim`, `embedded`, `periodic`, `location` | Supported | Supported | Supported |
| `representatives` | Supported | Supported | Unavailable |
| `n_threads`, `critical`, `coeff` | Supported | Supported | Supported |
| `threshold` | Numeric cutoff, `None` or `np.inf` | Numeric cutoff. Omit it or pass `np.inf` for no cutoff | Numeric cutoff, `None` or `np.inf` |
| Essential deaths | `np.inf` by default, raw with `inf_cutoff=False` | Raw `DBL_MAX` by default, `np.inf` with `inf_cutoff=True` | `np.inf` |

Use aligned CPU arrays for the low-level bindings. The high-level
`compute_ph` copies unaligned NumPy views into aligned storage.
For PyTorch tensors on a GPU, use [`cripser.torch`](torch.md).

### Migrating from computePH to compute_ph

Both native functions remain supported. When switching to `cripser.compute_ph`,
use `filtration="V"` for `cripser.computePH` and `filtration="T"` for
`cripser.computePH_T` (also available as `cripser.tcripser.computePH`).
Pass options such as `maxdim` by keyword.

If your code expects `DBL_MAX` (the largest finite `float64`) for essential
deaths, set `inf_cutoff=False`. These checks compare the entire output,
including row order and pixel coordinates.

```python
import numpy as np
import cripser

image = np.array([[1, 0, 1, 1],
                  [0, 1, 0, 1],
                  [1, 0, 1, 1]], dtype=np.float64)

raw_v = cripser.computePH(image, maxdim=1)
v = cripser.compute_ph(image, filtration="V", maxdim=1, inf_cutoff=False)
np.testing.assert_array_equal(v, raw_v)

raw_t = cripser.computePH_T(image, maxdim=1)
t = cripser.compute_ph(image, filtration="T", maxdim=1, inf_cutoff=False)
np.testing.assert_array_equal(t, raw_t)

ph = cripser.compute_ph(image, filtration="T", maxdim=1)
finite = ph[np.isfinite(ph[:, 2])]
print(finite[:, :3])  # [[1. 0. 1.]]
```

By default, `compute_ph` reports the essential component's death as `np.inf`,
so the last filter keeps only the loop. Applying `np.isfinite` to the raw
death column would also keep the essential component.

## Parallelism

By default (`n_threads=0`) the computation can use every core. Set
`CRIPSER_NUM_THREADS` before the first computation to limit the automatic
worker count. A positive `n_threads` overrides that setting. Small inputs
can use fewer workers. The result does not depend on the worker count.

**Allow for two threads per image when computing both H₀ and H₁ in 2D.**
The two sweeps can run concurrently even with `n_threads=1` or
`CRIPSER_NUM_THREADS=1`. Computing only H₀ (`maxdim=0`) or only H₁
(`top_dim=True`) avoids that split.

The native computation releases the Python GIL, so independent images can
also be processed concurrently. In the main thread, Ctrl-C stops it with
`KeyboardInterrupt`. This example schedules up to four images at once.

```python
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cripser

rng = np.random.default_rng(0)
images = [rng.random((32, 32)) for _ in range(8)]
with ThreadPoolExecutor(max_workers=4) as pool:
    results = list(pool.map(lambda a: cripser.compute_ph(a, maxdim=1, n_threads=1), images))
```

The following table shows which steps can run in parallel.

| Computation | Parallel work | Sequential work |
| --- | --- | --- |
| Nonperiodic 1D | Scan each block of the signal using stack contraction, sort only the emitted finite pairs and write the output | Merge the remaining stacks |
| 2D | Grid copy, scans and sorts. Large, detailed images can use tiled union-find sweeps. Otherwise H₀ and H₁ can run concurrently. | Each individual sweep without tiling |
| 3D and 4D input, [from critical cells](cli.md#computation-from-critical-cells) | Copy into the grid, scans, sorts and the matrix reduction | H₀ and top-dimension union-finds |
| Reduction of every cell: `critical=False`, periodic 1D input | Copy into the grid, scan and sort of the edges for H₀ | Union-find and matrix reduction |
| `top_dim=True` [shortcut](concepts.md#top-dimensional-shortcut) (3D and 4D) | Copy into the grid, scans and sorts | Union-find (2D `top_dim=True` takes the 2D path above) |
| [`euler_curve`](analysis.md#euler-characteristic-curves) | All | Nothing |
| [`betti_numbers`](#betti-numbers-of-a-mask) (1D–3D) | Row and plane scans, Euler characteristic | Boundary seam merges |
| Cycles of `representatives=True` or `"array"` | Cell enumeration and sorts, cycle extraction (and in 4D H₂ cycle reconstruction and `"array"` decoding) | Spanning-tree union-find sweeps, and in 4D the reduction of destroying squares |
| [`compute_zigzag`](zigzag.md) | Cell-run construction (`CRIPSER_NUM_THREADS`) | Union-find, dynamic spanning forest, and matrix reduction |

More threads help 3D and 4D input most
([benchmarks](benchmarks.md#images-and-volumes)).

Each image processed at the same time needs its own grid and reduction state.

## Synthetic arrays

`cripser.datasets` generates arrays for examples, tests, and benchmarks. Each
function returns a C-contiguous `float64` array. Random generators take
`seed`, an integer or a `numpy.random.Generator`.

| Function | Array |
| --- | --- |
| `uniform_noise(shape, levels=None, seed=None)` | Independent uniform values in [0, 1). With `levels=k`, integers 0, …, k−1 with many ties. |
| `gaussian_random_field(shape, sigma=2.0, seed=None)` | White noise convolved with a Gaussian kernel (periodic), standardized; features are about `sigma` grid units in size. |
| `sphere(shape, radius=None, center=None)` | Distance to a circle (2D), 2-sphere (3D), or 3-sphere (4D). The diagram has one long bar in dimension `ndim - 1`. |
| `torus(shape, major_radius=None, minor_radius=None, center=None)` | Distance to a torus surface in 3D, with the axis of revolution along the last axis. |
| `distance_to_points(shape, points=10, seed=None)` | Distance to the nearest of a set of points, random or given. The sublevel sets are unions of balls. |

The shape generators return distances, so `arr <= t` is the shape thickened
by `t`. Thresholding at about one grid unit gives a binary shape with known
Betti numbers:

```python
import numpy as np
import cripser
from cripser import datasets

shell = np.where(datasets.torus((32, 32, 16)) <= 0.85, 0.0, 1.0)
ph = cripser.compute_ph(shell, maxdim=2)
print([int(np.sum((ph[:, 0] == k) & (ph[:, 1] == 0))) for k in range(3)])  # [1, 2, 1]
```

## Downloaded volumes

`cripser.datasets.fetch(name)` loads a real 3D or 4D volume as a C-contiguous
`float64` array, downloading it on first use:

| Name | Shape | Content | Source |
| --- | --- | --- | --- |
| `bonsai` | 256×256×256 | CT of a bonsai tree | volvis.org, S. Roettger (University of Stuttgart) |
| `foot` | 256×256×256 | Rotational X-ray of a human foot | volvis.org, Philips Research |
| `skull` | 256×256×256 | Rotational X-ray of a skull phantom | volvis.org, Siemens Medical Solutions |
| `aneurism` | 256×256×256 | Rotational angiography of head arteries | volvis.org, Philips Research |
| `engine` | 128×256×256 | CT of an engine block | volvis.org, General Electric |
| `mri_ventricles` | 124×256×256 | MRI of a head, cerebrospinal fluid cavities | volvis.org, D. Bartz (University of Tübingen) |
| `fuel` | 64×64×64 | Simulated fuel injection | volvis.org, SFB 382 (DFG) |
| `hydrogen_atom` | 128×128×128 | Simulated electron probability density | volvis.org, SFB 382 (DFG) |
| `tacc_turbulence` | 256×256×256 | Enstrophy of isotropic turbulence (continuous values) | G. D. Abram, G. P. Johnson (TACC), D. A. Donzis |
| `fmri_haxby` | 40×64×64×121 | BOLD fMRI time series | Haxby et al. 2001, OpenNeuro ds000105 |

The 3D volumes come from the
[Open SciVis Datasets](http://klacansky.com/open-scivis-datasets/) collection
and are indexed `[z, y, x]`. `fmri_haxby` is indexed `[x, y, z, t]`, as in
nibabel. `datasets.VOLUMES[name]` holds the shape, description, and full
credit; acknowledge the source when publishing results.

```python
import cripser
from cripser import datasets

bonsai = datasets.fetch("bonsai")
ph = cripser.compute_ph(bonsai[::2, ::2, ::2], maxdim=2)  # 128³, as in the benchmarks
bold = datasets.fetch("fmri_haxby")
ph4 = cripser.compute_ph(bold[..., :10], maxdim=3)        # first 10 time points
```

Files are saved in `~/.cache/cripser` (`$XDG_CACHE_HOME/cripser` when set);
set `CRIPSER_DATA_DIR` or pass `data_home=` to use another directory. Each
download is checked against a SHA-512 digest stored in the package.

## Related helpers

[Zigzag persistence](zigzag.md) covers `compute_zigzag` for sequences of
binary masks. [Plotting and vectorization](analysis.md) covers `plot_diagrams`,
`plot_features`, `plot_barcode`, `plot_curves`, `plot_persistence_image`,
`select_pairs`, `to_gudhi_diagrams`, `to_gudhi_persistence`, `group_by_dim`, and the
[vectorizations](analysis.md#which-vectorization): `persistence_statistics`,
`betti_curve`, `persistence_landscape`, `euler_curve`, `euler_transform`,
`persistence_image` and `create_PH_histogram_volume`, with `fit_curves` and
`fit_persistence_image` for the settings of a dataset.
[Representative cycles](cycles.md) covers `plot_cycle` and `plot_cycles`.
[I/O](io.md) covers loaders and transforms, and [PyTorch](torch.md) differentiable
computation, losses and distances.
