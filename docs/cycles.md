# Representative homology cycles

[Manual](README.md) · [Output semantics](concepts.md) · [Plotting](analysis.md)

## Compute and select cycles

Pass `representatives=True` or `representatives="array"` to the NumPy
function `cripser.compute_ph` or its native bindings `computePH` and
`computePH_T` to obtain `(pairs, cycles)`. The PyTorch interface returns
only the pairs. Each `cycles[i]` is a generator at
birth for the dimension and interval in `pairs[i]`. For example, an H₀ cycle is
a vertex of the newly born component. At a merger, that vertex becomes part of
the surviving component. Keep the same indices when filtering or sorting the
two outputs.

With `representatives=True`, each `cycles[i]` is a list of cells (`list[list[int]]`).
With `representatives="array"`, each `cycles[i]` is a zero-copy `int32` NumPy
array view of shape `(n_cells, 4)` (or `(n_cells, 5)` in 4D) into one shared
cell buffer, which takes much less time and memory on large or noisy inputs.
Keeping one view keeps the shared buffer alive; call `.copy()` on selected
cycles to release the rest.

The two reductions match rows by dimension, birth and death. For example,
two disjoint rings can both have the H₁ interval `[0, 1)`. Either ring's cycle
can then accompany either row's creator and destroyer coordinates. To locate
a particular ring among such ties, inspect the cells in the returned cycles.

Endpoints match by value, so `-0.0` and `0.0` are the same endpoint.

```python
import numpy as np
import cripser

image = np.ones((7, 7), dtype=np.float64)
image[1:6, 1:6] = 0.0
image[2:5, 2:5] = 1.0
pairs, cycles = cripser.compute_ph(image, maxdim=1, representatives=True)
h1_pairs, selected = cripser.select_pairs(pairs, dim=1, finite=True, return_index=True)
h1_cycles = [cycles[i] for i in selected]
```

[`select_pairs`](analysis.md#select-intervals) can also select by lifetime, by a
region of the image, or the longest intervals.

## Cell encoding

Each row of a cycle encodes one cell.

- 1D–3D: `[x, y, z, cell_type]`.
- 4D: `[x, y, z, w, cell_type]`.

All listed cells have coefficient one in F₂. The coordinates identify the
cell's lower corner on the grid, in NumPy axis order. These grid anchors
can differ from the [input locations](concepts.md#creator-and-destroyer-cells)
in the pair table. For example, in the T-construction a nonperiodic axis
of length `n` has vertices numbered 0 through `n`. With `embedded=True`,
the anchors refer to the padded grid.

`cell_type` identifies the axes spanned by the cell within its dimension.
In planar H₁ cycles, type 0 means an
x-edge from `(x, y)` to `(x + 1, y)`, and type 1 means a y-edge from `(x, y)` to
`(x, y + 1)`. It is not a homology-dimension field. With
[periodic boundaries](concepts.md#periodic-boundaries), a cell at the last
index of a periodic axis that spans the axis reaches index 0: an x-edge at
`(n - 1, y)` joins `(n - 1, y)` to `(0, y)`.

Convert a list chain to an array with `np.asarray(cycles[i], dtype=np.int32)`
if convenient, or pass `representatives="array"` to receive `int32` arrays
directly. A representative is a homology cycle, not a unique or necessarily
shortest geometric outline. Where a new edge splits a hole in two, both loops
through that edge represent the new interval. The one returned can go around the
part that fills in later, and then does not contain the destroyer of the interval.

## Plot planar loops

With the variables from the first example:

```python
import matplotlib.pyplot as plt

ax = cripser.plot_cycles(
    h1_cycles,
    image=image,
    labels=[f"H₁ #{i}" for i in selected],
)
plt.show()
```

`plot_cycle` and `plot_cycles` draw planar H₁ representatives and return a
Matplotlib axis. The image appears as with Matplotlib's `imshow`: `x`, the first
axis of the array, runs down, and `y` to the right. Without `image=`, pass an
`ax=` that already shows it.

In the V-construction the cells join the centers of pixels. In the
T-construction they run along the borders between pixels, and with
`embedded=True` they use the padded grid. Give the plot the same options as
`compute_ph`, and it puts the cells in their places:

```python
options = dict(filtration="T")
t_pairs, t_cycles = cripser.compute_ph(image, representatives=True, **options)
_, selected = cripser.select_pairs(t_pairs, dim=1, return_index=True)
cripser.plot_cycles([t_cycles[i] for i in selected], image=image, **options)
plt.show()
```

`embedded` and `periodic` work the same way. Cycles in the padding of `embedded`
lie outside the image, and the plot extends to them. With `periodic` and `image=`,
an edge at a seam appears at both borders.

[`plot_features`](analysis.md#features-on-the-image) numbers the longest intervals
on the image and in the diagram, and outlines their loops with `cycles=cycles`.

The [main notebook](../demo/cubicalripser.ipynb#representative-cycles) includes
an example with two figure-eight peaks.

## Cost and restrictions

The cycles are computed over F₂ after the pairs; they are not available with
another [coefficient field](concepts.md#coefficient-fields) (`coeff`). H₁
cycles are paths in a minimum spanning forest of the grid's edges, closed by
the edge that creates the class. In 3D and 4D the degree `d - 1` computation
uses a dual spanning tree and accounts for winding along periodic axes.
On a fully periodic grid, the H_d cycle consists of all top cells. Only H₂
of 4D input needs a matrix reduction to reconstruct the cycle.

Building the returned Python lists with `representatives=True` often takes most
of the time; `representatives="array"` avoids those lists. The cycles of a
noisy input can contain many times more cells than the input has voxels
([benchmarks](benchmarks.md#representative-cycles)).

The option is disabled by default, and then costs nothing. Neither
`representatives=True` nor `representatives="array"` can be combined with
`top_dim=True` (which uses a separate Alexander-duality shortcut) or `coeff != 2`,
and every axis must be at most 32760. The C++ CLI does not expose this option.
