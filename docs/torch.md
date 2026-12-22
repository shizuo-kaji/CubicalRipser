# PyTorch and diagram distances

[Manual](README.md) · Previous: [Plotting and vectorization](analysis.md) · Next: [Related software](related-software.md)

The `cripser.torch` namespace, batch API and segmentation loss require a
[build from source](installation.md#build-from-source) of the development
version. With PyPI 0.1.0, use `from cripser import compute_ph_torch, finite_lifetimes`
for differentiable persistence on a single array.

**PyPI 0.1.0** reverses the gradient sign when you pass `embedded=True`
to `compute_ph_torch`. Use the default `embedded=False` or build from
source for the [gradient correction](release-notes.md).

## Differentiable persistent homology

Install PyTorch alongside CubicalRipser. Importing `cripser` alone leaves
PyTorch unloaded. The `cripser.torch` API works without POT.

```python
import torch
import cripser
from cripser.torch import compute_ph, finite_lifetimes

x = torch.rand(32, 32, requires_grad=True)
ph = compute_ph(x, maxdim=1, filtration="V")
loss = finite_lifetimes(ph, dim=0).sum()
loss.backward()
print(x.grad.shape)  # torch.Size([32, 32])
```

Here `compute_ph` is an alias for `cripser.compute_ph_torch`.
`cripser.compute_ph` remains the NumPy entry point. The torch module also
exposes `compute_ph_torch`, `finite_lifetimes` and `persistence_image`.

The function accepts `filtration="V"`, `maxdim=3`, `top_dim=False`,
`embedded=False`, `location="yes"`, `periodic=False`, `n_threads=0`,
`critical=True` and `coeff=2` as keyword options.
Use `periodic=True` for all axes or a sequence of booleans for selected axes.
The result is a PH
table with the [same column layout](python-api.md#output-table) as the NumPy
API. `finite_lifetimes(ph, dim=None)` selects finite-death intervals, optionally
restricted to one homology dimension, and returns `death - birth`.

## How gradients work

The forward pass uses the NumPy backend on the CPU. Contiguous `float32`
inputs stay in that format until the C++ code copies them into its
double-precision grid. This saves one full-size `float64` input buffer.
Both `compute_ph` and `compute_ph_batch` return tables on the input device.
The tables use `float64` on CPU and CUDA. On Apple MPS they use `float32`,
so the embedded boundary value `-DBL_MAX` appears as `-inf`. To keep every
coordinate exactly representable, the MPS APIs reject spatial axes longer
than 2²⁴ + 1. [Native size limits](python-api.md#input-shape-and-memory-layout)
still apply. PH runs on the CPU even when the input is on a GPU.

The backward pass routes birth/death gradients to creator/destroyer voxel
locations, treating the pairing as fixed. Coordinates and dimension columns
are not differentiable. Pairings change discretely, so gradients are
piecewise-defined rather than smooth everywhere. Nonfinite endpoints and
out-of-bounds locations do not receive gradient contributions.

With `embedded=True` the input enters with a minus sign. Backward
therefore negates the endpoint gradients, including when `top_dim=True`.
The dual computation already maps its endpoints back to the requested
filtration. Only the sign of the requested embedding matters. Ties may
select different valid locations on the dual path. For training, start
with `embedded=False, top_dim=False` unless you need those conventions.

For `compute_ph`, every tensor axis is a spatial direction. Use
[`compute_ph_batch`](#independent-batches) for independent samples. For `threshold`,
`representatives`, or `inf_cutoff`, use the NumPy entry point.
See the [API comparison](python-api.md#low-level-bindings).

## Independent batches

`compute_ph_batch` returns a list of differentiable PH tables on the input
device, in batch order. The tables can have different row counts. This
example uses the first image's finite interval to build a loss.

```python
import torch
from cripser.torch import compute_ph_batch, finite_lifetimes

images = torch.tensor([[[0., 1.], [1., 0.]],
                       [[0., 0.], [0., 0.]]], requires_grad=True)
tables = compute_ph_batch(images, filtration="V", maxdim=0)
print([len(t) for t in tables])  # [2, 1]
finite_lifetimes(tables[0]).sum().backward()
print(images.grad[1].abs().sum().item())  # 0.0
```

Pass exactly one batch axis followed by `spatial_dims` axes, from 1 to 4.
The default is `(N, H, W)`. Set `spatial_dims=1` for `(N, L)` signals or
`spatial_dims=3` for `(N, D, H, W)` volumes. For `(N, C, H, W)` images,
select one channel with `images[:, c]` or compute all channels independently
with `compute_ph_batch(images.flatten(0, 1))`. The table for sample `i` and
channel `c` is then at index `i * C + c`. An empty batch returns `[]`.

The options of `compute_ph` apply to each map. A sequence passed as
`periodic` describes only the spatial axes. By default maps run one at a
time and the native code chooses its worker count. Pass a reusable
`ThreadPoolExecutor` as `executor=pool` to process maps concurrently.
The default `n_threads=None` then selects one native worker per map. See
[worker settings](#choosing-the-number-of-workers) for explicit overrides.
PH always runs on the CPU. With a pool, a GPU batch is copied to host
memory in full and several grids can be in use at once. The calling thread
transfers each result back to the original device.

## Topological loss for segmentation

Use `TopologicalLoss` to encourage a given number of foreground components,
loops and, in 3D, voids. Pass floating-point probabilities in [0, 1].
For binary logits, apply a sigmoid before the loss. A typical training step
combines this term with a pixelwise loss.

```python
import torch
from cripser.torch import TopologicalLoss

# A foreground ring with a weak center. Encourage one component and no holes.
p = torch.ones(1, 1, 3, 3)
p[0, 0, 1, 1] = 0.25
p.requires_grad_()
criterion = TopologicalLoss(target_betti=(1, 0), filtration="T")
loss = criterion(p)
loss.backward()
print(loss.item())              # 0.5625
print(p.grad[0, 0, 1, 1].item())  # -1.5, so gradient descent raises the center
```

The default `spatial_dims=2` uses the last two axes for each image.
**Set `spatial_dims=3` for volumes.** In particular, the default interprets
a rank-three tensor as a batch of images. Each leading batch and channel
index selects an independent map with the same target. Choose how to
combine the per-map losses with the `reduction` argument.

| Reduction | Result for input `(N, C, H, W)` |
| --- | --- |
| `"mean"` (default) | Scalar mean over all N × C maps |
| `"sum"` | Scalar sum |
| `"none"` | Tensor of shape `(N, C)`, useful for per-class weights |

An empty batch gives a differentiable zero for the two scalar reductions.
With `"none"` all leading axes are preserved, including empty ones.
A single image without leading axes gives a scalar in all three modes.

| Spatial axes | Single map | Batch | Batch with channels |
| --- | --- | --- | --- |
| `spatial_dims=2` | `(H, W)` | `(N, H, W)` | `(N, C, H, W)` |
| `spatial_dims=3` | `(D, H, W)` | `(N, D, H, W)` | `(N, C, D, H, W)` |

For one connected 3D object without tunnels or enclosed voids, use
`TopologicalLoss((1, 0, 0), spatial_dims=3)`. Omitted higher degrees are
ignored. Select the foreground channel first if the background should have
a different target.

The loss computes sublevel persistence on `-p`, so high foreground
probabilities enter first. T (default) connects diagonally touching pixels.
V uses four neighbors in 2D. The essential H₀ interval ends at probability
zero for scoring, giving it length `p.max()`. It counts as one component.
In each requested degree, the longest `target_betti[k]` bars contribute
`(1 - length)**2` each and all others contribute `length**2` each.
Sum these terms over degrees within a map. Every missing target bar adds
one to the loss but has no endpoints to receive a gradient. Combining this
loss with supervision helps when a desired feature is absent.

This is a penalty on lifetimes across thresholds. It cannot guarantee
exact Betti numbers at a chosen threshold. Ties in persistence can change
which pixels receive gradients. PH and scoring run on the CPU, with the
result returned to the input device in at least float32 precision.

### Choosing the number of workers

For one large image or volume, start with the default. It processes
one map at a time and lets the [native computation](python-api.md#parallelism)
choose its worker count. To limit PH workers per map, set
`TopologicalLoss(n_threads=2)`. This setting is independent of PyTorch's
intra-op thread count. CubicalRipser leaves global PyTorch settings alone.

For batches of independent maps, reuse a `ThreadPoolExecutor` across steps.
Pass it when calling the loss. The caller owns the pool and calls
`backward()` on the combined result. Keep the training loop outside that pool.

```python
from concurrent.futures import ThreadPoolExecutor
import torch
from cripser.torch import TopologicalLoss

criterion = TopologicalLoss(reduction="none")
with ThreadPoolExecutor(max_workers=2) as pool:
    logits = torch.randn(8, 1, 256, 256, requires_grad=True)
    per_map = criterion(logits.sigmoid(), executor=pool)  # (8, 1)
    per_map.mean().backward()
```

- `n_threads=None` (default) selects native auto scheduling without a pool
  and one native worker per map with a pool. Explicit `n_threads=0` uses
  native auto scheduling even with a pool. This can oversubscribe the CPU.
- For 2D H₀ and H₁, two sweeps can run concurrently even with
  `n_threads=1`. On a budget of eight CPU cores, try two or four pool
  workers with one native worker per map. Use fewer when several training
  processes share the machine.
- For 3D, try automatic native scheduling first. For a batch of volumes,
  also try dividing the available cores between the active maps. Avoid
  running a full set of native workers for each volume.
- A pool holds several grids at once. GPU inputs are copied to CPU once
  for the entire batch with a pool, or one map at a time without a pool.
  Prefer sequential maps if host memory is tight.

On an eight-core Apple M2, the following timings include forward and
backward through `TopologicalLoss` on random float32 maps. The default
computes one map at a time with native auto scheduling. The other setting
reuses a pool and sets `n_threads` per map. Each time is the median of
seven runs after one warm-up with PyTorch 2.11 and four intra-op threads.
MPS times include CPU transfers and device synchronization.

| Input | Pool workers × native workers | CPU, default → pool | MPS, default → pool |
| --- | --- | ---: | ---: |
| 8 images of 128² | 4 × 1 | 10.0 → 6.6 ms | 16.0 → 8.0 ms |
| 8 images of 256² | 4 × 1 | 35.8 → 17.0 ms | 43.0 → 19.7 ms |
| 4 images of 512² | 4 × 1 | 57.1 → 38.4 ms | 69.6 → 40.3 ms |
| 2 volumes of 48³ | 2 × 4 | 43.3 → 40.6 ms | 51.1 → 35.7 ms |

For the two volumes, two pool workers with only one native worker each
took 66.5 ms on CPU and 72.7 ms on MPS. For a single 1024² image on CPU,
automatic scheduling took 62.7 ms and one native worker took 84.6 ms.

Measure a full training step before choosing the pool size. In a small
two-layer convolutional model on MPS with eight 256² images, a 4 × 1
pool reduced the median step from 54.0 to 40.3 ms. Peak process memory
rose from 356 to 388 MiB. These figures include the model, cross-entropy
and topology losses, backward and an SGD update. They depend on the
model and hardware.

## Differentiable persistence images

Using `ph` from the first example, a smooth feature tensor can be constructed
before calling `backward` on a chosen loss:

```python
features = cripser.persistence_image(
    ph,
    homology_dims=(0, 1),
    birth_range=(0.0, 1.0),
    life_range=(0.0, 1.0),
    n_birth_bins=16,
    n_life_bins=16,
)
```

Keep feature ranges fixed across samples. See [persistence images](analysis.md#persistence-images)
for the remaining parameters. When experimenting with multiple backward
passes, recompute `ph` for each forward/backward cycle as usual in PyTorch.

## Wasserstein distance

Install `POT` in addition to PyTorch. `wasserstein_distance` accepts either
full PH tables or `(n, 2)` birth/death tensors:

```python
import torch
import cripser

a = torch.tensor([[0.0, 1.0], [0.2, 0.7]], requires_grad=True)
b = torch.tensor([[0.1, 0.9]])
distance = cripser.wasserstein_distance(a, b, p=2.0, q=2.0)
distance.backward()
```

The finite positive order `p` controls how matching costs are summed. For
the usual ground norms (`q >= 1`, including infinity), the distance from
a bar to the diagonal is `abs(death - birth) * 2**(1/q - 1)`. The supported
`0 < q < 1` convention uses the same midpoint projection. If one diagram is
empty, all bars in the other diagram match the diagonal. At an exact match
the backward pass returns a zero gradient.

Nonfinite pairs are dropped. With full PH tables, use `dim=k` to compare
one homology dimension. By default all dimensions are pooled.
Both inputs must be on the same device. The result uses that device and the
promoted input dtype, with at least float32 precision.
Lists and tuples of Python numbers with `float` coordinates use float64.
Use float32 NumPy arrays or PyTorch tensors for both inputs to obtain a float32
distance. For large coordinate offsets, supply float64 values at the start
to preserve small differences between endpoints.
`return_pth_power=True` returns the transport cost before taking the p-th root.

At extreme coordinate scales (for example, float64 distances around
`1e200` or `1e-200`), the function can evaluate a selected matching and
its first derivatives in log space on the CPU. This also applies to an
empty diagram. The result and gradients are returned on the input device.
A powered result may round to zero or infinity even when its coordinate
gradients are representable.

For two nonempty diagrams, POT finds the matching in units chosen by a power of
two. POT ignores cost differences below a tolerance. If this could change the
transport cost by more than one part in a million, the matching is computed again
with SciPy's `linear_sum_assignment`. This happens for diagrams with many nearly
equal long bars, for example, and takes a few times longer than POT.

At extreme scales, the function can also verify a matching directly when very
large and very small bars occur together. Some mixed-scale
assignments remain ambiguous at working precision. If a positive cost has
underflowed to zero or a cost has overflowed, and the matching could not
be verified, the function raises `FloatingPointError`. With a wide range of finite
costs, it warns that the matching and gradients may be inaccurate.

Applications: [Homology-enhanced CNNs](https://github.com/shizuo-kaji/HomologyCNN)
and [Pretraining CNNs without Data](https://github.com/shizuo-kaji/PretrainCNNwithNoData).
