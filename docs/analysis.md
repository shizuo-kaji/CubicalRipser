# Plotting and vectorization

[Manual](README.md) · [Representative cycles](cycles.md) · Next: [PyTorch](torch.md)

## Prepare a persistence table

The examples below share this setup:

```python
import numpy as np
import cripser

image = np.ones((7, 7), dtype=np.float64)
image[1:6, 1:6] = 0.0
image[2:5, 2:5] = 1.0
ph = cripser.compute_ph(image, maxdim=1)
```

By default, `compute_ph` reports essential deaths as `np.inf`. For a table
with embedded boundary births or raw `DBL_MAX` endpoints, use
`cripser.select_pairs(ph, finite=True)` to filter both columns. A finite
`threshold` can also truncate an interval, leaving it without a destroyer.

## Persistence diagrams

```python
import matplotlib.pyplot as plt

ax = cripser.plot_diagrams(ph, title="Ring filtration")
plt.show()
```

`plot_diagrams` accepts a PH table, a single `(n, 2)` birth/death array, or a
list, such as the output of `group_by_dim`. The tables can be PyTorch tensors.
It returns a Matplotlib axis; pass `ax=` to reuse one. Use `labels=` to name each
diagram, `value_range=(0, 1)` to give several plots the same axes, or `show=True`
to display directly. Each homology dimension always has the same color.
Infinite deaths are drawn on a line above the others, and births at minus
infinity, such as that of the frame with `embedded=True`, on a line left of
the others.

## Features on the image

```python
ax_image, ax_diagram = cripser.plot_features(image, ph, top=5)
plt.show()
```

`plot_features` numbers the longest intervals, 1 for the longest, both on the
image (or a signal with one axis) and in the diagram beside it. A number stands at
the creator of a component and at the destroyer of a hole, which is the extreme
pixel inside it. With `cycles=` from
[`representatives=True`](cycles.md#compute-and-select-cycles) it also outlines the
numbered loops. The image need not be the array that was computed: after
`compute_ph(-image)`, pass `image` to see it as it is.

## Barcodes

`cripser.plot_barcode(ph)` draws the intervals as bars, ordered by dimension and
birth. It suits [zigzag persistence](zigzag.md), where a feature in a single
frame has length 0: it lies on the diagonal of a diagram, and is a dot here.

## Select intervals

```python
longest = cripser.select_pairs(ph, dim=1, top=5)            # the longest first
long = cripser.select_pairs(ph, life_range=(0.2, None))     # lifetime at least 0.2
early = cripser.select_pairs(ph, birth_range=(None, 0.5), finite=True)

region = np.zeros(image.shape, dtype=bool)
region[2:5, 2:5] = True
inside, index = cripser.select_pairs(ph, mask=region, return_index=True)
```

`select_pairs` returns the rows that meet every condition given: `dim`,
`birth_range`, `death_range`, `life_range`, `finite`, and `mask`, a region of the
image that must contain the feature: the creator, or for the top dimension
(holes of an image, voids of a volume) the destroyer. A hole that is never filled
has only its creator. Rows without a location in the image fail the mask
test. `top` then keeps the longest intervals, counting infinite lifetimes
first and preserving table order among ties.

The result is a table again, for the plots and vectorizations below. The rows of a
PyTorch tensor keep their gradient. `return_index=True` also returns their
positions in `ph`, for example to
[select cycles](cycles.md#compute-and-select-cycles).

`cripser.finite_lifetimes(ph, dim=1)` returns the lifetimes of the finite intervals.

## GUDHI conversion and grouping

```python
diagrams = cripser.to_gudhi_diagrams(ph, maxdim=1)
persistence = cripser.to_gudhi_persistence(ph)
```

- `diagrams[k]` is an `(n_k, 2)` array of birth/death values for Hₖ. Empty
  dimensions are retained by default (`include_empty=True`).
- `persistence` is a list of `(dimension, (birth, death))` tuples.
- Both converters turn `DBL_MAX` and `-DBL_MAX`, which stand for infinite values,
  into `np.inf` and `-np.inf`.

For GUDHI plotting, pass the tuple representation:

```python
import gudhi as gd

gd.plot_persistence_diagram(persistence=persistence)
```

`cripser.group_by_dim(ph)[k]` gives the full rows for Hₖ. Each group keeps
all 9 columns for 1D–3D input or all 11 columns for 4D input. With `maxdim`,
the list has a group for each dimension up to it, also without an interval:
`h0, h1 = cripser.group_by_dim(ph, maxdim=1)`.

## Which vectorization

A vectorization turns a table with any number of intervals into an array of
fixed shape, for statistics, machine learning or a loss.

| Function | Result per homology dimension | To choose |
| --- | --- | --- |
| [`persistence_statistics`](#summary-statistics) | 40 numbers | Nothing |
| [`betti_curve`](#betti-curves) | Number of intervals at each value | Range |
| [`persistence_landscape`](#persistence-landscapes) | The largest tent heights at each value | Range |
| [`persistence_image`](#persistence-images) | Smooth density over birth and lifetime | Ranges, `sigma` |
| [`create_PH_histogram_volume`](#spatial-ph-histogram-volumes) | Intervals by location, on the grid of the image | Ranges, bins |
| [`euler_curve`](#euler-characteristic-curves) | One curve for all dimensions, from the image without its persistent homology | Range |

To compare the shapes in binary images, see the
[Euler transform](#euler-transform-of-a-shape).

For a dataset, fix `homology_dims` for all tables so that a missing degree
does not change the number of channels. These functions also accept PyTorch
tensors. For gradients through curves use `average=True`, and for histogram
volumes use a positive `weight_power`. See
[losses from vectorizations](torch.md#losses-from-vectorizations).
Kernels, silhouettes and other methods are in GUDHI, which reads the output of
[`to_gudhi_diagrams`](#gudhi-conversion-and-grouping).

## Summary statistics

```python
stats = cripser.persistence_statistics(ph, homology_dims=(0, 1))
print(stats.shape)  # (2, 40)
print(cripser.PERSISTENCE_STATISTICS[27], stats[1, 27])  # lifetime_mean 1.0
```

For the births, deaths, midpoints and lifetimes of the finite intervals: mean,
standard deviation, median, interquartile range, range, and the 10th, 25th, 75th
and 90th percentiles. Then the number of intervals, the persistent entropy, and the
longest and the total lifetime. `PERSISTENCE_STATISTICS` holds the 40 names. The
first 38 are the persistence statistics of
[Ali et al.](https://arxiv.org/abs/2212.09703), who compared 13
vectorizations. Infinite intervals are left out, and a dimension without finite
intervals gives zeros. The statistics have different scales: standardize them
before training a model.

## Betti curves

```python
settings = cripser.fit_curves(ph, homology_dims=(0, 1))
print(settings)  # {'homology_dims': (0, 1), 'value_range': (0.0, 1.0)}
curves = cripser.betti_curve(ph, **settings, n_bins=32)
print(curves.shape)  # (2, 32)
```

Curves are comparable only on the same range. For a dataset, pass its training
diagrams to `fit_curves` and use the result for every sample, as with
[persistence images](#settings-for-a-dataset). The range goes from the smallest
to the largest finite birth or death. Without `value_range`, each diagram gets
its own.

Bin `i` covers `np.linspace(*value_range, n_bins + 1)[i:i + 2]`. By default a
curve holds the mean over each bin, to which every interval contributes, however
short. `average=False` gives the number of intervals at the center of each bin.
Infinite intervals count in both.

`cripser.plot_curves(curves, **settings)` draws curves over the centers of their
bins. It also takes [landscapes](#persistence-landscapes), with fainter lines for
the later layers, and [Euler curves](#euler-characteristic-curves).

## Persistence landscapes

```python
landscape = cripser.persistence_landscape(ph, **settings)
print(landscape.shape)  # (2, 10, 32): homology channel, layer, value
```

Each finite interval gives a tent `max(0, min(t - birth, death - t))`.
The first layer holds the largest height at each bin center, the second
holds the next largest, and missing layers are zero. Heights have the
same units as the filtration values. Infinite intervals are left out.
When comparing with `gudhi.representations.Landscape` (GUDHI 3.13),
match the sample locations and divide its heights by √2.

The defaults are `n_layers=10` and `n_bins=32`. Increase the number of
layers to retain more overlapping tents, or the number of bins to sample
shorter intervals that can fall between consecutive bin centers.

## Euler characteristic curves

```python
euler = cripser.euler_curve(image, value_range=settings["value_range"])
print(euler.shape)  # (32,)
```

The Euler characteristic of the sublevel sets is the alternating sum of the
Betti curves of every dimension. `euler_curve` counts it from the image itself,
which takes [much less time](benchmarks.md#vectorizations) than persistent homology.
`filtration`, `periodic` and `n_threads` are those of `compute_ph`, and `average`
that of `betti_curve`. For superlevel sets, pass
`np.negative(image, dtype=np.float64)` to avoid integer overflow.
Without `value_range`, the curve covers the finite values of the image.

## Euler transform of a shape

```python
shape = image == 0
features = cripser.euler_transform(shape)
print(features.shape)  # (9, 32)
```

The Betti numbers of a binary image say how many holes a shape has, and nothing
about its form. The Euler characteristic transform sweeps a line across the shape
in 16 directions (a plane in 32 directions for a volume) and takes the
[Euler curve](#euler-characteristic-curves) of each sweep. Pass one shape at a
time, with voxels of equal lengths along the axes.

The sweep is centered on the centroid. By default its radius is the distance
to the farthest foreground pixel or voxel. Set a common `radius` in grid units
to preserve differences in scale.

With `rotation_invariant=True` (default), the 2D transform keeps the mean
and the magnitudes of the nonzero Fourier frequencies across directions.
The 3D transform keeps the mean and standard deviation. Sampling a finite
set of directions on a grid gives only approximate rotation invariance.
These summaries can also lose the distinction between mirror images.
Use `rotation_invariant=False` to keep each direction's curve.

## Persistence images

A persistence image is a smooth summary in birth/lifetime space: a Gaussian
at each interval, weighted by its lifetime and sampled on a grid.

```python
pi, metadata = cripser.persistence_image(
    ph,
    homology_dims=(0, 1),
    n_birth_bins=32,
    n_life_bins=32,
    return_metadata=True,
)
print(pi.shape)  # (2, 32, 32): homology channel, lifetime, birth
```

### Settings for a dataset

Images are comparable only when they share dimensions, ranges and `sigma`.
`fit_persistence_image` chooses them from a list, or any iterable, of tables.
Fit them once, on the training samples, and use them for every sample:

```python
from cripser import datasets

diagrams = [
    cripser.compute_ph(datasets.gaussian_random_field((64, 64), sigma=size, seed=seed), maxdim=1)
    for size in (2, 4) for seed in range(20)
]
train = diagrams[::2]

settings = cripser.fit_persistence_image(train, homology_dims=(0, 1))
features = np.stack([cripser.persistence_image(d, **settings) for d in diagrams])
print(features.shape)  # (40, 2, 16, 16)
```

| Key | Value |
| --- | --- |
| `homology_dims` | As given; otherwise the dimensions with a finite interval in some diagram. |
| `birth_range` | From the smallest to the largest birth. If they are equal, as for binary images, centered there and as long as `life_range`. |
| `life_range` | From 0 to the longest lifetime. |
| `sigma` | An eighth of the longer range, so that the images do not depend on the unit of the values. |

The settings are a dict of plain numbers, which can be stored as JSON. They
cover every finite interval of these dimensions, and one range serves all of
them. A few extreme values, such as those of defective pixels, stretch the
ranges and leave little detail for the rest: remove them from the input, or
set the ranges yourself.

In later samples, intervals can lie outside the ranges. They still contribute
through the tails of their Gaussians, but less. With `return_metadata=True`,
`metadata["lifetime_outside"]` is their share of the total lifetime.

### Parameters

| Parameter | Meaning |
| --- | --- |
| `homology_dims` | Channel order; otherwise inferred from finite dimensions present. |
| `n_birth_bins`, `n_life_bins` | Resolution; both default to 16. |
| `birth_range`, `life_range` | Coordinate ranges; otherwise those that `fit_persistence_image` gives for this diagram alone. |
| `quantile_range` | Estimate omitted ranges from two quantiles instead, such as `(0.1, 0.9)`. The longest lifetimes then lie outside. |
| `sigma` | Gaussian width in the units of the values; by default an eighth of the longer range. |
| `weight_power` | Weight by `max(lifetime, 0) ** weight_power`; default 1.0. |
| `drop_nonfinite` | Infinite intervals never add to the image. With `False`, their dimensions count among those present when `homology_dims` is omitted. |
| `normalize` | If true, L1-normalize each channel. |
| `return_metadata` | Also return ranges, centers, and counting statistics. |

`cripser.plot_persistence_image(pi, **settings)` draws one panel for each dimension,
with every pixel centered at its birth and lifetime.

Both functions also accept PyTorch tensors, and `persistence_image` supports
gradients through its smooth kernel calculation; see
[PyTorch integration](torch.md#losses-from-vectorizations).

## Spatial PH histogram volumes

A histogram volume counts intervals at their creator or destroyer locations,
preserving the original image grid:

```python
hist = cripser.create_PH_histogram_volume(
    ph,
    image_shape=image.shape,
    homology_dims=(0, 1),
    n_birth_bins=4,
    n_life_bins=4,
    birth_range=(0.0, 1.0),
    life_range=(0.0, 1.0),
    location="birth",
)
print(hist.shape)  # (32, 7, 7)
```

The shape is `(channels, *image_shape)`, with
`channels = len(homology_dims) * n_life_bins * n_birth_bins`.
Choose `location="death"` for destroyer locations, or one location for each
dimension: `location=("birth", "death")` puts both the components and the holes of
an image where they are, at the extreme pixel inside. Supply `image_shape` or
`reference_volume` to define the grid. Infinite intervals are dropped by
default; `return_metadata=True` adds bin edges, ranges, and counting statistics.

Omitted ranges go from the 10% to the 90% quantile over the finite intervals of
`homology_dims`. Intervals outside a range go to its first or last bin.
Rows whose selected location is outside the image are skipped. For example,
with `location="death"` a class still alive at `threshold` has no location
to count. Give the same ranges for every sample of a dataset, for example the
`birth_range` and the `life_range` from
[`fit_persistence_image`](#settings-for-a-dataset).

`stride=4` counts in blocks of 4 voxels along each axis, or give one length per
axis. An axis of length `n` then has `ceil(n / stride)` entries. `weight_power=1`
adds the lifetime of each interval instead of 1. The histogram of a PyTorch
tensor is a tensor, and with weights it has a gradient.

This helper requires the coordinate columns and returns a dense array: the
default `float32` result takes 4 bytes for each of its
`channels * product(grid)` entries. The 32 channels of a 128³ volume take
256 MiB, or 4 MiB with `stride=4`.

## Same Dice, different hole lifetimes

In the [interactive example](https://shizuo-kaji.github.io/CubicalRipser/#dice),
the target is a 5 × 5 square on a 7 × 7 grid. The predicted foreground
probability `p` is 0.95 inside and 0.05 outside. Lower one pixel's probability
in each prediction. At a cutoff of 0.50, all three masks miss one target
pixel and have no false positives, so Dice is 48/49 (about 0.9796).

| Changed pixel | New probability | H₁ interval for `1 - p` | Lifetime |
| --- | ---: | --- | ---: |
| Edge (1, 3) | 0.05 | None | — |
| Center (3, 3) | 0.49 | [0.05, 0.51) | 0.46 |
| Center (3, 3) | 0.05 | [0.05, 0.95) | 0.90 |

The edge pixel leaves a notch connected to the outside. The two center
errors produce identical binary masks at 0.50. To distinguish them, run
`compute_ph(1 - p, filtration="T", maxdim=1)` before thresholding. In the
[T-construction](concepts.md#v-and-t-constructions), a square enters when
`1 - p <= t`. At *t* = 0.51 the first center pixel fills its hole, while
the second hole remains open until *t* = 0.95.

[Run the complete Python example](../demo/dice.py) with NumPy and
CubicalRipser. Both holes have destroyer (3, 3). In other images a
destroyer marks the pixel that fills a hole and need not be its center.
