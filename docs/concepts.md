# Constructions and output semantics

[Manual](README.md) · [Python API](python-api.md) · [Representative cycles](cycles.md)

## Filtration direction

CubicalRipser computes sublevel-set persistent homology: cells enter as the
filtration value increases. H₀ tracks connected components, H₁ tracks loops,
and H₂ tracks enclosed voids. Coefficients are in F₂.

For an interval `[birth, death)`, the class exists from `birth` until `death`.
Its lifetime is `death - birth`. An essential class never dies and has death
`np.inf` in the convenience Python API, or `DBL_MAX` in raw/CLI output.

To study bright structures first, negate the intensities in floating point.
Negating a `uint8` array in its original dtype would wrap 255 to 1.

```python
import numpy as np
import cripser

image = np.array([[0, 1, 0], [1, 255, 1], [0, 1, 0]], dtype=np.uint8)
ph_bright = cripser.compute_ph(np.negative(image, dtype=np.float64), maxdim=1)
```

The reported birth/death values are then in the negated filtration.
Negating the input and enabling `embedded` are different operations: embedding
also changes boundary treatment for Alexander duality.

### Missing values

A NaN value cannot be placed in the order of a filtration, so an input with a
NaN value is an error: `compute_ph` raises `ValueError`, and the CLI programs
exit with status 1. The message gives the NaN's index. To leave values out of
the filtration, such as missing ones, replace them with `np.inf`, which never
enters because cells at or above the threshold never enter. With
`embedded=True`, which negates the values, use `-np.inf`.

```python
missing = np.isnan(image)
ph = cripser.compute_ph(np.where(missing, np.inf, image), maxdim=1)
```

Under the V-construction, no cell containing such a vertex enters. Under the
T-construction, the top-dimensional cell itself is left out, but its faces can
still enter with neighboring top-dimensional cells.

## V and T constructions

| | V-construction | T-construction |
| --- | --- | --- |
| Input values belong to | Vertices (0-cells) | Top-dimensional cells |
| Other cells receive | Maximum of incident vertex values | Minimum of incident top-cell values |
| Pixel connectivity in 2D | 4-neighborhood | 8-neighborhood |
| Python | `filtration="V"` | `filtration="T"` |
| CLI | `cubicalripser` | `tcubicalripser` |

Diagonal pixels can therefore connect differently. Choose the construction
according to the meaning of your data, and use the same construction when
comparing with another library.

## Alexander duality and embedding

The following computations are related by Alexander duality:

```bash
./build/cubicalripser --output v.csv input.npy
./build/tcubicalripser --embedded --output t_embedded.csv input.npy
```

They are not identical tables. `--embedded` converts the input `I` to
`-I^infty` in the paper's notation; it changes filtration signs and the treatment
of permanent cycles. For corresponding **finite** intervals in an ambient
dimension `d`, the duality reverses dimensions `k ↔ d - 1 - k` and endpoints
`(birth, death) ↔ (-death, -birth)`. Essential classes need separate treatment.
In the computation, the negated values are surrounded by cells at `-DBL_MAX`,
which enter first: at both ends of 1D input, and around 2D–4D input along x,
y and every other axis of length more than 1, except
[periodic](#periodic-boundaries) axes.
The reverse V/T correspondence is tested in
[`test_alexander.py`](../tests/test_alexander.py).

The ambient dimension `d` is the number of input axes, so for 1D input H₀
corresponds to H₀. The two ends of a 1D input are components born at
`-DBL_MAX`: one never dies, and the other dies at `-min(I)`, when the last
value enters. This class is the counterpart of the input's class that never
dies, so every H₀ interval of one construction, `(min(I), inf)` included, is
an interval `(-death, -birth)` of the other construction embedded. For 1D
input, the two constructions give the same pairs. A periodic 1D input has no
ends: embedded, it is the negated input on the circle. To embed a 1D signal as
a strip in the plane instead, pass it as a 2D array of shape `(n, 1)`; H₀ then
corresponds to H₁.

For the mathematical construction, see
[Duality in Persistent Homology of Images](https://arxiv.org/abs/2005.04597)
by Adelie Garin et al.

`cripser.dual_embedding(arr)` is a separate array helper: it returns shape
`(n1 + 1, ..., nd + 1)` by taking minima of incident input cells. It does not
itself compute PH or perform the sign-changing `embedded=True` operation.

## Top-dimensional shortcut

`top_dim=True` / `--top_dim` computes only the top dimension: H₁ for 2D input,
H₂ for 3D, H₃ for 4D, and H₀ for 1D, where it is the ordinary computation. The
pairs are those of the ordinary computation in that dimension, for both
constructions and with or without `embedded`; `maxdim` is ignored.

By Alexander duality, the top-dimensional classes of one construction
correspond to the H₀ classes of the other construction with the embedding
flipped, with `(birth, death)` mapped to `(-death, -birth)`. These are computed
by union-find, which takes less time and memory than reducing every cell; the
default computation of 3D/4D input from its critical cells can take less.
An input with an axis of length 1 is computed in full and the top dimension
kept. With [periodic boundaries](#periodic-boundaries), the same union-find
computes the top dimension by the duality of the torus.

Creator and destroyer locations follow the conventions below, but with tied
values they can differ from those of the ordinary computation. `top_dim`
cannot be combined with representative cycles.

## Periodic boundaries

`periodic=True` / `--periodic` identifies the two ends of every axis, so the
array is computed on a torus: along each axis, the last entry is adjacent to
the first. In Python, a sequence with one boolean per axis selects the
periodic axes; for example, `periodic=[False, True]` computes a 2D array on a
cylinder.

```python
field = cripser.datasets.gaussian_random_field((64, 64), sigma=3, seed=0)
ph = cripser.compute_ph(field, maxdim=2, periodic=True)
```

Along a periodic axis of length `n`, the V-construction has `n` vertices,
with an edge from the last to the first, and the T-construction has `n`
top-dimensional cells, with the last and the first sharing a face. Connectivity
across the identified ends is the same as inside the array (4- or
8-neighborhood in 2D).

When every axis of a `d`-dimensional array is periodic, the domain is the
`d`-torus, with `C(d, k)` independent `k`-dimensional classes. The full
filtration therefore ends with essential classes in every dimension up to
`d`: one H₀ class, `d` H₁ classes, …, and one H_d class born at the largest
value. `maxdim` can then be as large as `d` (for example `maxdim=2` for 2D
input, `maxdim=4` for 4D input); otherwise it is bounded by `d - 1`. A
cylinder or another product with a non-periodic axis has no H_d.

Creator and destroyer locations index the input array, as described below. A
periodic axis needs length at least 2. Representative cycles are available; a
cell anchored at the last index of a periodic axis and spanning it reaches
index 0.

With `embedded=True`, only the axes that are not periodic get the embedding's
boundary layer. The two constructions are then dual as in
[Alexander duality](#alexander-duality-and-embedding), with the torus formed by the periodic
axes in place of the sphere: the finite intervals of one construction in
dimension `k` are those of the other construction, embedded, in dimension
`d - 1 - k`, with `(birth, death)` mapped to `(-death, -birth)`. Essential
classes do not correspond in this way. `top_dim=True` uses the duality to
compute dimension `d - 1` by union-find. With every axis periodic, the `d`
essential classes of that dimension are born, in reverse, where the cycles of
the other construction first wind around one more independent direction of
the torus (counted over F₂); the union-find tracks the winding of its cycles
for this.

2D input with a periodic axis is computed by the dedicated 2D algorithm, which
computes H₁ by the same duality; it takes about 10% longer than without
periodic axes. 1D input with a periodic axis is computed by the general
algorithm used for 3D and 4D input, which limits each axis to 32760. In 3D and
4D, essential classes in dimension 1 and above lengthen the cohomology
reduction: for a 100³ random volume with every axis periodic, the computation
takes about 1.7 times as long as reducing every cell without periodic axes, and
for a 28⁴ random array about 6.5 times as long, with 4.4 times the memory.
Periodic axes also leave out the faster
[computation from critical cells](cli.md#computation-from-critical-cells),
which input without them takes by default. `top_dim=True` is not affected by
this.

## Creator and destroyer cells

The creator cell gives birth to a class; the destroyer cell kills it. For H₀,
a component is born at its lowest filtration value, and a connecting cell can
kill the component with the higher birth value.

The output records input-grid locations associated with these cells: a voxel
whose value is the cell's filtration value, chosen among the cell's vertices
(V-construction) or the top-dimensional cells containing it (T-construction).
Such locations help localize a class, but do not describe an entire cycle; use
[representative cycles](cycles.md) for that. Creators and destroyers need not
be unique, particularly when input values tie.

For a 3D interval with both locations in the input, the ordinary sublevel
filtration satisfies:

```text
arr[x2, y2, z2] - arr[x1, y1, z1] = death - birth
```

Here `(x1, y1, z1)` is the creator location and `(x2, y2, z2)` the destroyer.
With `embedded=True` / `--embedded`, the filtration uses negated values at
those locations:

```text
arr[x1, y1, z1] - arr[x2, y2, z2] = death - birth
```

Use the analogous number of indices for other input dimensions. The `x`, `y`,
`z`, `w` names refer to NumPy axes 0, 1, 2, 3, not physical coordinates or a
plotting library's horizontal/vertical convention.

A missing or out-of-image location is `-1` in every coordinate column. This
includes the destroyer of a class still alive when the computation ends (even
if a finite `threshold` was supplied) and the creator of a class born in the
embedding's boundary padding. Check both coordinate tuples before applying
the formulas: NumPy interprets `-1` as an index into the last slice.

Thanks to Nicholas Byrne for suggesting the location convention and providing
test code. See also [the output column reference](python-api.md#output-table).
