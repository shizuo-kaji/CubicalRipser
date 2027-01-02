# Zigzag persistence

[Manual](README.md) · [Python API](python-api.md) · [Output semantics](concepts.md)

Zigzag persistence tracks topological features through a sequence of binary
images or volumes, such as segmentation masks of a video or a time-lapse
volume. Features may appear, disappear, and reappear; unlike ordinary
persistence, the frames need not grow monotonically.

## What is computed

Frame `t` of the input defines a cubical complex `K_t`, built with the
V-construction (mask entries are vertices) or the T-construction (mask entries
are top-dimensional cells), as in [V and T constructions](concepts.md#v-and-t-constructions).
Consecutive frames are joined through their intersection or their union:

```text
connect="intersection":  K_0 ← K_0 ∩ K_1 → K_1 ← K_1 ∩ K_2 → … → K_{T-1}
connect="union":         K_0 → K_0 ∪ K_1 ← K_1 → K_1 ∪ K_2 ← … ← K_{T-1}
```

The result is the barcode of this zigzag in each homology dimension, with
coefficients in F₂ or, with `coeff=p`, in F_p (see
[Coefficient fields](#coefficient-fields)).

The intersection and union operate on **complexes**. For example, in the
T-construction, two adjacent squares in successive frames share an edge
even when the two masks have no common foreground pixel. In the
V-construction, the union of two separate single-vertex frames contains
no edge, even if the vertices are neighbors.

## Computation

```python
import numpy as np
import cripser

frames = np.zeros((4, 7, 7), dtype=bool)
frames[0:3, 1:6, 1:6] = True   # a square in frames 0-2
frames[1:3, 3, 3] = False      # with a hole in frames 1-2
frames[3, 6, 6] = True         # a dot in frame 3

zz = cripser.compute_zigzag(frames)
print(zz[:, :3])
# [[0.  0.  2. ]
#  [0.  3.  3. ]
#  [1.  0.5 2. ]]
```

```text
cripser.compute_zigzag(masks, *, filtration="V", connect="intersection", maxdim=3,
                       exhaustive=True, coeff=2)
```

| Parameter | Meaning |
| --- | --- |
| `masks` | Array of shape `(T, n1)`, `(T, n1, n2)`, or `(T, n1, n2, n3)`. The first axis is time. Every axis must be nonempty. Boolean or integer values are accepted, with nonzero entries present. |
| `filtration` | `"V"` (default) or `"T"`. |
| `connect` | `"intersection"` (default) or `"union"`. |
| `maxdim` | Highest homology dimension to compute; bounded by the number of spatial axes minus one. |
| `exhaustive` | Exhaustive reduction for two spatial axes (see [Method and cost](#method-and-cost)). The result does not depend on it. |
| `coeff` | Compute with coefficients in F_p for this prime p below 2³¹; default 2. Only H₁ of sequences with three spatial axes can depend on it. See [Coefficient fields](#coefficient-fields). |

Real-valued data must be thresholded first, for example `masks = video <= level`
for sublevel sets. `cripser.load_series` stacks image files along axis 0, which
matches the expected layout. C- and Fortran-contiguous boolean arrays can
be used directly. Integer masks require a boolean array for the result of
`masks != 0`. Noncontiguous boolean views also require a copy.

## Output table

The result is a `float64` array of shape `(n, 9)` with the same columns as
[`compute_ph`](python-api.md#output-table):

```text
dim, birth, death, x1, y1, z1, x2, y2, z2
```

`birth` and `death` are the first and last positions at which the class is
alive, in frame units. Position `t` is frame `t`; position `t + 0.5` is the
complex connecting frames `t` and `t + 1`. The interval includes both ends, so
a class present only in frame `t` is reported as `(t, t)`.

For an endpoint **inside the observation window**, its open or closed type
depends on the direction of the inclusion. A birth is closed when the arrow
points from the preceding position to the birth position. A death is closed
when the arrow points from the following position to the death position.

| Connection | Integer endpoint (frame) | Half-integer endpoint (connecting complex) |
| --- | --- | --- |
| `intersection` | Closed | Open |
| `union` | Open | Closed |

For example, take three frames with a single point in the middle frame and
empty frames on either side. With `intersection`, its H₀ interval has first
and last positions `(1, 1)`. With `union`, the point also belongs to both
connecting complexes, giving `(0.5, 1.5)`. Both intervals have closed ends.

A class already present in the first frame has `birth = 0`; a class still
present in the last frame has `death = T - 1`. These values mark the limits
of observation.

`(x1, y1, z1)` and `(x2, y2, z2)` are voxel locations of the cells whose
addition or deletion creates and destroys the class: the lowest corner of the
cell, clamped to the image for the T-construction. Unused axes are 0. A class
alive in the last frame is not destroyed within the sequence; its destroyer is
`-1` in every coordinate column, as for an essential class of ordinary
persistence. As in ordinary persistence, these locations localize a class but
do not describe it completely.

Rows are sorted by dimension, birth, death and then endpoint coordinates.
`cripser.plot_barcode(zz)` shows a single-position interval as a dot.
`cripser.to_gudhi_diagrams(zz)` preserves the endpoint values. Interpret
them as first and last positions even after conversion.

## Relation to ordinary persistence

- With a single frame, every interval is `(0, 0)` and the counts per dimension
  are the Betti numbers of `K_0`.
- When each frame contains the previous one and `connect="intersection"`, the
  intervals are those of the sublevel filtration of the first frame at which
  each voxel is present. An ordinary interval `[b, d)` appears as
  `(b, d - 0.5)`; intervals still alive in the last frame end at `T - 1`.
- Reversing the frames reverses every interval: `(b, d)` becomes
  `(T - 1 - d, T - 1 - b)`.

## Coefficient fields

`coeff=p` computes with coefficients in F_p for a prime p below 2³¹, as for
[`compute_ph`](concepts.md#coefficient-fields); the default is 2. Only the H₁
intervals of sequences with three spatial axes can depend on p. H₀ is the same
over every field, and so is the highest dimension (H₁ for two spatial axes, H₂
for three): by Alexander duality its intervals are those of the reduced H₀ of
the complements, that is, of their components apart from the unbounded one.

For example, let C be a closed curve that winds twice along a solid torus T.
The loop of C is twice the loop of T, so the inclusion of C in T is zero on H₁
over F₂ and an isomorphism over F₃. For the frames T, C, T with
`connect="intersection"`, H₁ has the intervals `(0, 0)`, `(0.5, 1.5)` and
`(2, 2)` over F₂ and the single interval `(0, 2)` over F₃.

Over F_p the matrix reduction carries a coefficient with each entry, and only
where the result can depend on p. For one or two spatial axes, and for
`maxdim=0`, the computation is that over F₂. With three spatial axes, two of
the three reductions carry coefficients: both give intervals of H₁, and one of
them part of H₂ as well. The third, which gives the rest of H₂, is that over
F₂. See [interval counts for both fields](benchmarks.md#zigzag-persistence).

## Method and cost

The computation follows [FastZigzag](https://arxiv.org/abs/2204.11080)
(T. K. Dey and T. Hou, ESA 2022). Each maximal run of frames during which a
cell stays present becomes one cell of an up-down filtration, whose barcode is
read from the ordinary persistence of its coned filtration.

- Memory includes a spatial index, a table of cell runs and the columns
  retained during reduction. The run table supports at most 2³¹ − 1 runs.
  With the T-construction the spatial grid has one more vertex than the
  mask has entries along each axis.
- Time depends mainly on the number of runs and on the structure of the
  sequence. Masks that change little between frames are fast to process;
  frame-to-frame noise multiplies the runs and the work.
- `maxdim=0` builds only vertices and edges and computes H₀ directly without
  matrix reduction. For `maxdim >= 1`, every dimension is reduced because what
  the higher ones find shortens the reduction of the lower ones (clearing).
- For two spatial axes, `exhaustive=True` (default) keeps the reduced columns
  of the dimension-1 computation exhaustively reduced. The option has no effect
  for one or three spatial axes or `maxdim=0`, and the result does not depend
  on it.
- The parallel builder uses up to 32 MiB for packed cell histories and
  8 MiB for histograms. These limits apply to those buffers only. For
  histories that exceed the budget or sequences longer than 16,384 frames,
  the code scans the frames sequentially and tracks open runs.
  `CRIPSER_NUM_THREADS` limits the parallel builder. The GIL is released,
  so independent sequences can also be processed concurrently as described in
  [Parallelism](python-api.md#parallelism).
- Inputs have one to three spatial axes. Representative cycles and the
  command-line programs do not support zigzag persistence.
