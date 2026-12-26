# PyTorch and diagram distances

[Manual](README.md) · Previous: [Plotting and vectorization](analysis.md) · Next: [Related software](related-software.md)

## Differentiable persistent homology

Install PyTorch alongside CubicalRipser. Importing `cripser` alone leaves
PyTorch unloaded. Only the [Wasserstein distance](#wasserstein-distance) and
[loss](#wasserstein-loss) need POT.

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
exposes `compute_ph_torch`, `finite_lifetimes`, the
[vectorizations](#losses-from-vectorizations) and these losses:

| Loss | Use |
| --- | --- |
| [`TopologicalLoss`](#topological-loss-for-segmentation) | Foreground probabilities with known Betti numbers, or a mask for each image |
| [`LandscapeLoss`](#landscape-loss) | Images with any values, compared with target images |
| [`TotalPersistenceLoss`](#total-persistence) | Removal of small features, without a target |
| [`WassersteinLoss`](#wasserstein-loss) | As `LandscapeLoss`, by optimal matching. Slower; needs POT |

`cripser.wasserstein_distance` gives the [distance of two diagrams](#wasserstein-distance).

The function accepts `filtration="V"`, `maxdim=3`, `top_dim=False`,
`embedded=False`, `location="yes"`, `periodic=False`, `n_threads=0`,
`threshold=None`, `critical=True` and `coeff=2` as keyword options.
Use `periodic=True` for all axes or a sequence of booleans for selected axes.
A death at the `threshold` is a constant and has no gradient.
The result is a PH
table with the [same column layout](python-api.md#output-table) as the NumPy
API. `finite_lifetimes(ph, dim=None)` selects finite intervals, optionally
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
[`compute_ph_batch`](#independent-batches) for independent samples. For
`representatives` or `inf_cutoff`, use the NumPy entry point.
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
a different target. `degree_weights=(1, 0.5)` weights the terms of H₀ and H₁.

### A target for each image

When the numbers of components and holes differ between images, pass the true
masks with the call. The loss counts their Betti numbers in every degree:

```python
import torch
from cripser.torch import TopologicalLoss, betti_numbers

masks = torch.zeros(2, 1, 8, 8)
masks[0, :, 1:6, 1:6] = 1
masks[0, :, 3, 3] = 0       # one component with a hole
masks[1, :, 1:3, 1:3] = 1
masks[1, :, 5:7, 5:7] = 1   # two components
print(betti_numbers(masks).tolist())  # [[[1, 1]], [[2, 0]]]

logits = torch.randn(2, 1, 8, 8, requires_grad=True)
loss = TopologicalLoss()(logits.sigmoid(), masks)
loss.backward()
```

If only the numbers are known, pass them instead, as an integer tensor with the
leading axes of the probabilities: `criterion(p, target_betti=counts)`. This also
saves counting again for masks that do not change. `betti_numbers` uses the same
connectivity as the loss (`filtration="T"` by default), and its difference
between a predicted and a true mask is the Betti error of a segmentation.

We trained a small U-Net on 96 noisy 64 × 64 images of one to three rings with
gaps. After 40 epochs with cross-entropy and Dice, 30 more followed with one of
these terms added, with weight 0.3. Means over six runs, on 300 test images:

| Added term | Images with the right numbers of components and holes | Dice |
| --- | --- | --- |
| None | 40% | 0.879 |
| `TopologicalLoss` with the masks | 56% | 0.887 |
| `LandscapeLoss` with the masks | 57% | 0.888 |
| `WassersteinLoss` with the masks, weight 0.6 | 56% | 0.887 |
| `TopologicalLoss((2, 2))` for every image | 30% | 0.865 |

A wrong common target did harm. `TopologicalLoss` takes the
[least time](benchmarks.md#pytorch-losses). The weight matters: in a separate sweep,
`TopologicalLoss` had little effect up to 0.1 and reduced Dice at 3.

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

Measure a full training step before choosing the pool size: the best one depends
on the model and the hardware. [Some timings](benchmarks.md#pytorch-losses)

## Landscape loss

`LandscapeLoss` compares the [persistence landscapes](analysis.md#persistence-landscapes)
of images with those of target images. The values need not be probabilities, nor
the target binary, and the loss also depends on the values at which features
appear and vanish:

```python
import torch
from cripser.torch import LandscapeLoss

target = torch.rand(4, 1, 32, 32)
output = torch.rand(4, 1, 32, 32, requires_grad=True)
criterion = LandscapeLoss(value_range=(0.0, 1.0))
loss = criterion(output, target)
loss.backward()
```

Set `value_range` to the range of the values: those outside it are clipped to it
and get no gradient. `superlevel=True` takes high values first. For
probabilities and masks, use `LandscapeLoss(filtration="T", superlevel=True)`,
which sees the same intervals as `TopologicalLoss`. An interval as long as the
range adds about one to the loss if only one of the two images has it.

The loss does not see where features are. Add a pixelwise loss if that matters.

## Wasserstein loss

**Try the losses above first.** `WassersteinLoss` was not more accurate in our
[segmentation test](#a-target-for-each-image), and it can take much longer. It
matches each interval of the output with one of the target or with the diagonal,
and pulls it there. The other options are those of `LandscapeLoss`:

```python
import torch
from cripser.torch import WassersteinLoss

masks = torch.zeros(2, 1, 32, 32)
masks[:, :, 8:24, 8:24] = 1
masks[:, :, 14:18, 14:18] = 0
probabilities = torch.rand(2, 1, 32, 32, requires_grad=True)
criterion = WassersteinLoss(filtration="T", superlevel=True)
loss = criterion(probabilities, masks)
loss.backward()
```

The time depends on the number of intervals in both images. With masks as
targets it is a few times that of `LandscapeLoss` at most. With two noisy images it
grows quickly, to [over a thousand times as long](benchmarks.md#pytorch-losses) for
256² pixels.

The loss sums `W_p ** p` over the dimensions, with values in units of
`value_range`. `p=2` and `q=2` (default) are the order and the ground norm of
[`wasserstein_distance`](#wasserstein-distance). An interval as long as the range
adds 0.5 if only one of the two images has it, half as much as in
`LandscapeLoss`, so the weight should be about twice as large.

## Total persistence

`TotalPersistenceLoss` sums `lifetime ** power` over all but the longest
intervals. It removes small features from images with any values:

```python
import torch
from cripser.torch import TotalPersistenceLoss

noisy = torch.randn(1, 32, 32)
image = noisy.clone().requires_grad_()
# Leave the two longest components besides the infinite one, and no loops.
simplify = TotalPersistenceLoss(keep=(2, 0), power=1)
loss = (image - noisy).square().sum() + 0.1 * simplify(image)
loss.backward()
```

`power=2` (default) acts most on the longer ones of the penalized intervals,
`power=1` on all alike, which removes short ones entirely. Without a term that
keeps the image close to the data, the loss flattens it.

These losses take the axes, `reduction`, `n_threads` and `executor` of
[`TopologicalLoss`](#topological-loss-for-segmentation).

## Losses from vectorizations

The [vectorizations](analysis.md#which-vectorization) take tensors, return
tensors on the same device, and pass gradients back to the image. A loss can
therefore compare the topology of an image with that of a target, or a layer can
use them as features. `LandscapeLoss` does this for batches; by hand:

```python
import torch
from cripser.torch import compute_ph, persistence_landscape

def landscape(x):
    return persistence_landscape(
        compute_ph(x, maxdim=1), homology_dims=(0, 1), value_range=(0.0, 1.0))

target = torch.rand(32, 32)
image = torch.rand(32, 32, requires_grad=True)
loss = (landscape(image) - landscape(target)).square().mean()
loss.backward()
print(image.grad.shape)  # torch.Size([32, 32])
```

**Fix the ranges, and `sigma` for persistence images.** When omitted, they follow
each diagram and carry no gradient. Use the known range of the values, or
[`fit_curves`](analysis.md#betti-curves) and
[`fit_persistence_image`](analysis.md#settings-for-a-dataset) on a dataset.

| Function | Gradient |
| --- | --- |
| `persistence_landscape` | Each entry moves the birth or the death of one interval. |
| `persistence_statistics` | All statistics except the number of intervals. |
| `betti_curve`, `euler_curve` | Endpoints inside the range. With `average=False` the curves are step functions, without a gradient. |
| `persistence_image` | Every interval, through the smooth kernel. |
| `create_PH_histogram_volume` | The lifetimes, with a positive `weight_power`. |

`euler_curve` takes the image itself, not a table. Where several values are
equal, a gradient is one of several possible choices.

The functions differ much as a loss. We optimized a 48 × 48 image towards the
vectorization (H₀ and H₁) of an image of two separate rings, with the mean
squared difference as the loss and 400 steps of Adam at a learning rate of 0.02.
Six runs started from one noisy ring and six from noise:

| Loss | Runs that ended with two rings |
| --- | --- |
| `persistence_landscape`, 10 layers (default) | 12 of 12 |
| `persistence_image` | 3 of 12, with about 50 components |
| `persistence_landscape`, 1 layer | 2 of 12, with 9 and 12 components |
| `betti_curve` | 0 of 12 |
| `persistence_statistics` | 0 of 12 |
| `euler_curve` | 0 of 12 |

A ring counts if its H₁ interval is longer than half the range. All of these
losses fell by 90% or more, so a small loss alone does not show that the
topology is right: check the diagram. This is one small task. In training, combine
such a term with a pixelwise loss, and use
[`TopologicalLoss`](#topological-loss-for-segmentation) for known Betti numbers.

When experimenting with multiple backward passes, recompute `ph` for each
forward/backward cycle as usual in PyTorch.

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
