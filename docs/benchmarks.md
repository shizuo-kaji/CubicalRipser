# Benchmarks

[Manual](README.md) · [Comparison tools](related-software.md) · [Thread settings](python-api.md#parallelism)

## Performance comparison

These measurements use the computation code in **0.2.0**. The
[recorded measurements](../demo/benchmarks/README.md#using-the-recorded-measurements)
include the individual trials. Start with the [offline checks](../demo/benchmarks/README.md#offline-checks)
or [run the full comparison](../demo/benchmarks/README.md#intervals-and-memory).
Times and peak memory depend on the input and the system. Compare methods
within each table.

### Computing all intervals

The CPU comparison uses C-contiguous float64 arrays, open boundaries
and coefficients in F₂. Uniform noise uses seed 107. For the 128³ scan,
we took every second voxel of [Bonsai CT](python-api.md#downloaded-volumes)
along each axis. GUDHI CC and SK denote CubicalComplex and
CubicalPersistence in GUDHI 3.13.0. Flash Cubical was tested on 3D V only.

Each entry is the median in ms for five calls in rotating order after one
warm-up. We timed native outputs, including locations for CubicalRipser.
Outside the timed calls we checked all intervals by degree, including
multiplicities and infinite deaths. The intervals agreed exactly.

| Input | V/T | CR auto | CR (1) | GUDHI CC | GUDHI SK | Flash |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Uniform noise 10⁶ | V | 14.8 | 33.7 | 537 | 9.8 | — |
| Uniform noise 10⁶ | T | 15.9 | 35.0 | 700 | 9.9 | — |
| Uniform noise 1024² | V | 66.0 | 79.4 | 1,912 | 1,927 | — |
| Uniform noise 1024² | T | 70.4 | 87.8 | 2,562 | 44.1 | — |
| Bonsai CT 128³ | V | 93.0 | 326 | 7,797 | 7,689 | 470 |
| Bonsai CT 128³ | T | 72.8 | 282 | 9,378 | 9,512 | — |
| Uniform noise 20⁴ | V | 79.0 | 230 | 1,442 | 1,422 | — |
| Uniform noise 20⁴ | T | 66.0 | 220 | 1,814 | 1,815 | — |

CR auto uses CubicalRipser's automatic scheduling. CR (1) requests one
worker. GUDHI SK was faster on the signals and the 2D T image.
In 2D the two sweeps can run concurrently even with one worker requested.

### Memory on the full CT volume

Each entry is peak resident memory in MiB for one call in a fresh
process, including the interpreter, input and output. We checked all
degrees, including the one infinite H₀ interval, after measuring the peak.
Both GUDHI interfaces matched every interval in V and T. Flash Cubical
matched the V intervals.

| Bonsai CT 256³ | Intervals | CR auto | CR (1) | GUDHI CC | GUDHI SK | Flash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V | 92,828 | 502 | 499 | 10,997 | 11,041 | 1,696 |
| T | 109,008 | 475 | 474 | 12,635 | 12,679 | — |

## Options

Each column gives peak resident memory in MiB on the same V input.
Each measurement uses a fresh process and includes Python, the array and
the result. Uniform noise uses seed 107. The periodic case includes H_d
on the d-torus. The last row requests one worker and reduces every cell.

| Setting | Noise 1024² | Bonsai CT 128³ | Noise 20⁴ |
| --- | ---: | ---: | ---: |
| Default | 105 | 113 | 73 |
| `maxdim=0` | 91 | 100 | 55 |
| `top_dim=True` | 90 | 106 | 59 |
| `periodic=True, maxdim=d` | 106 | 115 | 78 |
| `coeff=3` | — | 113 | 77 |
| `coeff=65521` | — | 115 | 81 |
| `critical=False, n_threads=1` | — | 312 | 150 |

In 2D the last three settings use the same planar algorithm, so we
omit them. On the 3D and 4D inputs the full reduction returned the same
table as the default, including endpoint locations and row order.

**Coefficient fields.** On a separate 64³ array of uniform noise with
seed 107, the three fields each gave 47,970 H₁ intervals. Counting
multiplicities, six intervals over F₂ were absent over F₃ and six over
F₃ were absent over F₂. F₃ and F₆₅₅₂₁ agreed on all intervals. See
[coefficient fields](concepts.md#coefficient-fields) for why this can happen.

## Representative cycles

On the 96³ field, 2,790 intervals required more than a million cells
across their cycles. These V computations used seed 107 and σ = 3 for
the Gaussian fields. For each input, the [two output formats](cycles.md)
returned identical pair tables and the same cells in each cycle.

| Input | Intervals | Cells across all cycles |
| --- | ---: | ---: |
| Gaussian field 1024² | 12,176 | 2,016,226 |
| Gaussian field 96³ | 2,790 | 1,391,710 |
| Uniform noise 10⁴ | 4,341 | 251,343 |

## Zigzag persistence

Thresholding `gaussian_random_field(shape, sigma=4, seed=0)` at values
strictly above zero gives a smooth sequence, with time on the first axis.
[`compute_zigzag`](zigzag.md) returned 1,389 intervals for 100 frames
of 256² over F₂. For 16 frames of 64³ it returned 165 over each of F₂
and F₃. The [extended comparison](../demo/benchmarks/README.md#intervals-and-memory)
with `--extras` reproduces these counts, the cycle sizes and the options table.

## PyTorch losses

These are **milliseconds per U-Net update**, including forward and
backward passes, transfers and the optimizer step. The network ran on
the GPU and persistence on the CPU. The inputs were noise and the
targets were binary masks. We report the median of ten synchronized
updates after two warm-ups. Within each round all methods started
from the same model weights and buffers.

The first column of times uses only the pixel loss. The other columns
add a count penalty with precomputed target Betti numbers. CR divides
native workers among concurrent maps in 3D and requests one per map in
2D. CR (1) requests one per map in both cases. CR parallelizes each map loss. The GUDHI
wrapper parallelizes persistence and scores the maps in sequence. See the
[wrapper in the benchmark script](../demo/benchmarks/README.md#learning-experiments).

| Batch | Pixel only | CR | CR (1) | GUDHI wrapper |
| --- | ---: | ---: | ---: | ---: |
| 8 × 128² | 6.9 | 20.7 | 19.5 | 52.1 |
| 8 × 256² | 9.1 | 37.2 | 38.3 | 191 |
| 4 × 48³ | 9.5 | 86.3 | 61.1 | 480 |
| 2 × 64³ | 9.9 | 115 | 121 | 1,147 |

For the same two image batches, replacing the count penalty with
[landscape loss](torch.md#landscape-loss) gave 44.4 and 72.6 ms per
update. With [Wasserstein loss](torch.md#wasserstein-loss) the updates
took 41.0 and 81.4 ms. Both losses use the full target masks.

### Loss values and gradients

We evaluated the same count loss in CubicalRipser and our GUDHI wrapper.
Across 80 random maps the largest absolute loss difference was below
2 × 10⁻¹⁵. Input gradients agreed on all 40 continuous maps and differed
on all 40 maps quantized to eight levels.
See [gradient conventions at ties](torch.md#how-gradients-work).

On six held-out spleen CT scans at three checkpoints, the losses matched
on all 18 predictions. On 12 of them at least one input gradient differed
by more than 10⁻⁶.

For the validation-selected checkpoint, we also replayed each prediction
separately with one worker, including transfers and the input gradient.
Across four pairs of fresh processes the median times were **30.1 ms**
for CubicalRipser and **313 ms** for the wrapper. The wrapper took
7.50 to 10.75 times as long across the four pairs. Each process
time is the median of six scan medians, with three calls per scan.
The [replay protocol](../demo/benchmarks/README.md#learning-experiments)
describes the warm-up and ordering.

On the synthetic 3D task, the effect of the count loss varied across
training runs. We compared the percentage of test predictions with all
Betti numbers correct against pixel supervision alone. The paired change
was **+1.8 ± 12.8 percentage points** with deterministic cuDNN convolutions
and **-9.0 ± 14.7 points** in a separate run with the default settings
(mean and sample standard deviation over the same five seeds).
The runs used the same training and test masks. These observations do
not establish a consistent gain or identify the cause of the variation.

For a separate [comparison with torch-topological](../demo/benchmarks/README.md#comparison-with-an-existing-layer),
we used a 32³ volume of distinct values and T over F₁₁. All 10,879 finite
intervals matched. Evaluating the sum of squared finite lifetimes and
its gradient took 12.4 ms with CubicalRipser and 170 ms with
torch-topological 0.1.9 (CPU, one worker, median of six alternating runs).
