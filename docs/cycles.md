# Representative homology cycles

[Manual](README.md) · [Output semantics](concepts.md) · [Plotting](analysis.md)

## Compute and select cycles

Pass `representatives=True` to either Python computation API to obtain
`(pairs, cycles)`. Each `cycles[i]` is a generator at birth for the dimension
and interval in `pairs[i]`. For example, an H₀ cycle is a vertex of the newly
born component. At a merger, that vertex becomes part of the surviving
component. Keep the same indices when filtering or sorting the two outputs.

The two reductions match rows by dimension, birth and death. For example,
two disjoint rings can both have the H₁ interval `[0, 1)`. Either ring's cycle
can then accompany either row's creator and destroyer coordinates. To locate
a particular ring among such ties, inspect the cells in the returned cycles.

Endpoints match by value, so `-0.0` and `0.0` are the same endpoint. An input
with a NaN value cannot be ordered into a filtration, and `representatives=True`
rejects it with a `ValueError`.

```python
import numpy as np
import cripser

image = np.ones((7, 7), dtype=np.float64)
image[1:6, 1:6] = 0.0
image[2:5, 2:5] = 1.0
pairs, cycles = cripser.compute_ph(image, maxdim=1, representatives=True)
selected = np.flatnonzero((pairs[:, 0] == 1) & np.isfinite(pairs[:, 2]))
h1_cycles = [cycles[i] for i in selected]
```

## Cell encoding

A cycle is a list of cells, each encoded as:

- 1D–3D: `[x, y, z, cell_type]`.
- 4D: `[x, y, z, w, cell_type]`.

All listed cells have coefficient one in F₂. `cell_type` identifies the
orientation within the cell's dimension. In planar H₁ cycles, type 0 means an
x-edge from `(x, y)` to `(x + 1, y)`, and type 1 means a y-edge from `(x, y)` to
`(x, y + 1)`. It is not a homology-dimension field. With
[periodic boundaries](concepts.md#periodic-boundaries), a cell at the last
index of a periodic axis that spans the axis reaches index 0: an x-edge at
`(n - 1, y)` joins `(n - 1, y)` to `(0, y)`.

Convert a chain to an array with `np.asarray(cycles[i], dtype=np.uint32)` if
convenient. A representative is a homology cycle, not a unique or necessarily
shortest geometric outline.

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
Matplotlib axis. The `image=` overlay places the center of pixel `image[x, y]`
at vertex `(x, y)`, as in the ordinary V-construction above.

In the T-construction a pixel occupies a square, so its lower corner is
`(x, y)` and its center is `(x + 0.5, y + 0.5)`. To draw the image behind
a T-construction cycle, set the pixel boundaries explicitly:

```python
t_pairs, t_cycles = cripser.compute_ph(image, filtration="T", representatives=True)
nx, ny = image.shape
fig, ax = plt.subplots()
ax.imshow(image.T, origin="lower", extent=(0, nx, 0, ny), cmap="gray")
cripser.plot_cycles([t_cycles[i] for i in np.flatnonzero(t_pairs[:, 0] == 1)], ax=ax)
plt.show()
```

With `embedded=True`, the cycle cells use the padded grid. To overlay the
original 2D image, add one to both ends of its plotting extent along each
nonperiodic axis, for either construction. Cycles in the padding can extend
beyond the original image. On periodic axes the plot shows one copy of the
grid, with opposite edges identified.

The [main notebook](../demo/cubicalripser.ipynb#representative-cycles) includes
an example with two figure-eight peaks.

## Cost and restrictions

Representative computation uses direct boundary reduction over F₂, adding
bookkeeping and memory for chains. It is intended for inspection and
visualization; start with small arrays before using it on a large volume.

The option is disabled by default. With it disabled, the optimized
cohomology/coboundary path allocates and tracks no representative chains.
`representatives=True` cannot be combined with `top_dim=True`, which uses a
separate Alexander-duality shortcut. The C++ CLI does not expose this option.
