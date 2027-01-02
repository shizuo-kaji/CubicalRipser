# Benchmarks

[Manual](README.md) · [Comparison tools](related-software.md) · [Thread settings](python-api.md#parallelism)

## Development comparison

These measurements use the **development build for 0.2.0**. Record the
Git commit when comparing builds. Start with the [offline checks](../demo/benchmarks/README.md#offline-checks)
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
| Uniform noise 10⁶ | V | 15.2 | 33.9 | 635 | 9.9 | — |
| Uniform noise 10⁶ | T | 15.8 | 34.5 | 733 | 10.0 | — |
| Uniform noise 1024² | V | 66.2 | 79.4 | 1,992 | 2,126 | — |
| Uniform noise 1024² | T | 73.6 | 88.3 | 2,751 | 42.7 | — |
| Bonsai CT 128³ | V | 95.7 | 341 | 8,222 | 8,186 | 485 |
| Bonsai CT 128³ | T | 72.2 | 288 | 9,788 | 9,738 | — |
| Uniform noise 20⁴ | V | 85.3 | 250 | 1,686 | 1,804 | — |
| Uniform noise 20⁴ | T | 70.4 | 231 | 2,027 | 2,007 | — |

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
| T | 109,008 | 476 | 474 | 12,635 | 12,679 | — |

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
2D. CR (1) requests one per map in both cases. The GUDHI column uses the
[wrapper in the benchmark script](../demo/benchmarks/README.md#learning-experiments).

| Batch | Pixel only | CR | CR (1) | GUDHI wrapper |
| --- | ---: | ---: | ---: | ---: |
| 8 × 128² | 6.6 | 18.7 | 19.0 | 48.3 |
| 8 × 256² | 8.7 | 36.4 | 36.4 | 184 |
| 4 × 48³ | 9.0 | 78.0 | 60.6 | 451 |
| 2 × 64³ | 9.9 | 114 | 120 | 1,141 |

For the same two image batches, replacing the count penalty with
[landscape loss](torch.md#landscape-loss) gave 43.3 and 72.0 ms per
update. With [Wasserstein loss](torch.md#wasserstein-loss) the updates
took 39.7 and 79.0 ms. Both losses use the full target masks.

### Loss values and gradients

We compared the count penalty in CubicalRipser and the GUDHI wrapper on
six held-out spleen CT scans at three training checkpoints. The losses
matched on all 18 predictions. On 12 of them at least one input gradient
differed by more than 10⁻⁶. See
[gradient conventions at ties](torch.md#how-gradients-work).
Lower computation time does not guarantee better segmentation. On the
synthetic 3D task, adding the count loss reduced the fraction of predictions
with all Betti numbers correct by 9.0 percentage points on average
(paired sample standard deviation 14.7 points across five seeds).

For a separate [comparison with torch-topological](../demo/benchmarks/README.md#comparison-with-an-existing-layer),
we used a 32³ volume of distinct values and T over F₁₁. All 10,879 finite
intervals matched. Evaluating the sum of squared finite lifetimes and
its gradient took 15.1 ms with CubicalRipser and 203 ms with
torch-topological 0.1.9 (CPU, one worker, median of six alternating runs).
