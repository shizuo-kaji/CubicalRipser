# Benchmarks

[Manual](README.md) · [Comparison tools](related-software.md) · [Thread settings](python-api.md#parallelism)

## Development comparison

The [reproduction guide](../demo/benchmarks/README.md) includes two
small offline checks. These results use the development code after 0.1.1.
The [0.1.1 tables](#release-011) below use a different timing protocol and
include output conversions. Compare implementations within each table.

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

### Differentiating a loss

For a U-Net update on two 64³ noise volumes, the pixel loss alone took
9.9 ms. With a count penalty and cached target Betti numbers, the update
took 114 ms with parallel PH, 120 ms with one worker per map and 1,141 ms
with the PyTorch wrapper around GUDHI in the benchmark script. These are
medians of ten synchronized updates after two warm-ups, including transfers.
PH runs on the CPU. The network runs on the GPU. The wrapper is the
implementation in the [learning experiments](../demo/benchmarks/README.md#learning-experiments).

A second test used the same six held-out spleen CT scans at three training
checkpoints. The losses matched on all 18 predictions. On 12 of them at
least one input gradient differed by more than 10⁻⁶. See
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

## Release 0.1.1

All tables from here to the end of this page use the released package.

- [Comparison with GUDHI](#comparison-with-gudhi), with the [script](#reproduce-the-comparison)
- [Images and volumes](#images-and-volumes), on every core and on one thread
- [Options](#options) of `compute_ph` and [representative cycles](#representative-cycles)
- [Several arrays](#several-arrays)
- [Zigzag persistence](#zigzag-persistence)
- [Vectorizations](#vectorizations)
- [PyTorch losses](#pytorch-losses)

Compare times within a table. Each time is the median of five calls after a warm-up, in a process of its own.
Peak memory is that of a process that makes one call, with Python and the input.
Unless stated otherwise, the input is `float64` in C order, the construction is V,
every homology dimension is computed, and every core is used.

The inputs are from [`cripser.datasets`](python-api.md#synthetic-arrays): `uniform_noise`,
`gaussian_random_field` (smoothed noise, with `sigma` in pixels), and the CT volume
[`bonsai`](python-api.md#downloaded-volumes), for 128³ with every second voxel.

## Comparison with GUDHI

CubicalRipser and both interfaces of GUDHI 3.13.0, `CubicalComplex` and the scikit-learn
transformer `CubicalPersistence`, gave the same intervals in every dimension.
CubicalRipser was the fastest except on the image with the
[T-construction](concepts.md#v-and-t-constructions), for which `CubicalPersistence`
has an algorithm of its own.

| Input | V/T | CubicalRipser | one thread | `CubicalComplex` | `CubicalPersistence` |
| --- | --- | ---: | ---: | ---: | ---: |
| Uniform noise 1024² | V | 78 ms | 94 ms | 2.0 s | 2.0 s |
| Uniform noise 1024² | T | 79 ms | 97 ms | 2.6 s | 62 ms |
| Bonsai CT 128³ | V | 85 ms | 0.31 s | 12 s | 12 s |
| Bonsai CT 128³ | T | 65 ms | 0.27 s | 12 s | 12 s |

| Peak memory, input | V/T | CubicalRipser | one thread | `CubicalComplex` | `CubicalPersistence` |
| --- | --- | ---: | ---: | ---: | ---: |
| Uniform noise 1024² | V | 99 MiB | 97 MiB | 277 MiB | 357 MiB |
| Uniform noise 1024² | T | 99 MiB | 98 MiB | 297 MiB | 144 MiB |
| Bonsai CT 128³ | V | 122 MiB | 118 MiB | 1.4 GiB | 1.4 GiB |
| Bonsai CT 128³ | T | 113 MiB | 110 MiB | 1.6 GiB | 1.6 GiB |

The times include the conversion to one array of intervals per dimension. "One thread"
sets `CRIPSER_NUM_THREADS=1`; 2D input still uses two. GUDHI has its default settings.
Other inputs can give other results.

### Reproduce the comparison

In a new environment (on Windows, also install `psutil`):

```bash
python -m pip install cripser==0.1.1 gudhi==3.13.0 scikit-learn
python - <<'PY'
import numpy as np
from cripser import datasets
np.save("noise1024.npy", np.random.default_rng(107).random((1024, 1024)))
np.save("bonsai128.npy", datasets.fetch("bonsai")[::2, ::2, ::2])
PY
```

Save this as `measure.py`. It also checks the intervals against those of CubicalRipser.

```python
import sys
import time
from statistics import median

import numpy as np


def cripser_intervals(a, construction):
    import cripser
    ph = cripser.compute_ph(a, filtration=construction, maxdim=a.ndim - 1)
    return cripser.to_gudhi_diagrams(ph, maxdim=a.ndim - 1)


CELLS = {"V": "vertices", "T": "top_dimensional_cells"}


def cubical_complex(a, construction):
    import gudhi
    cc = gudhi.CubicalComplex(**{CELLS[construction]: a})
    cc.compute_persistence(homology_coeff_field=2, min_persistence=0)
    return [cc.persistence_intervals_in_dimension(k) for k in range(a.ndim)]


def cubical_persistence(a, construction):
    from gudhi.sklearn.cubical_persistence import CubicalPersistence
    transformer = CubicalPersistence(range(a.ndim), input_type=CELLS[construction],
                                     homology_coeff_field=2, min_persistence=0)
    return transformer.fit_transform([a])[0]


def peak_memory():
    if sys.platform == "win32":
        import psutil
        return psutil.Process().memory_info().peak_wset / 2**20
    import resource
    unit = 2**20 if sys.platform == "darwin" else 2**10
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / unit


path, construction, method = sys.argv[1:]
a = np.load(path)
compute = globals()[method]
result = compute(a, construction)
memory = peak_memory()  # of a single call
times = []
for _ in range(5):
    start = time.perf_counter()
    compute(a, construction)
    times.append(1000 * (time.perf_counter() - start))
print(f"{path} {construction} {method}: {median(times):.0f} ms, {memory:.0f} MiB")

for ours, theirs in zip(cripser_intervals(a, construction), result):
    ours, theirs = (x[np.lexsort(x.T)] for x in (ours, np.reshape(theirs, (-1, 2))))
    np.testing.assert_array_equal(ours, theirs)
```

```bash
for method in cripser_intervals cubical_complex cubical_persistence; do
    python measure.py noise1024.npy T $method
    python measure.py bonsai128.npy V $method
done
```

To compare with more programs, see [related software](related-software.md#run-the-comparison).

## Images and volumes

| Input | Intervals | Time | Time, `n_threads=1` | Peak memory |
| --- | ---: | ---: | ---: | ---: |
| uniform noise 1024² | 325,963 | 66 ms | 81 ms | 103 MiB |
| uniform noise 4096² | 5,220,008 | 0.83 s | 2.0 s | 935 MiB |
| smoothed noise 4096², σ = 1 | 1,491,536 | 0.42 s | 1.1 s | 669 MiB |
| smoothed noise 4096², σ = 3 | 195,210 | 0.41 s | 0.64 s | 554 MiB |
| bonsai 128³ | 48,222 | 81 ms | 0.31 s | 129 MiB |
| bonsai 256³ | 92,828 | 0.35 s | 2.1 s | 610 MiB |
| smoothed noise 256³, σ = 3 | 49,348 | 0.34 s | 2.3 s | 596 MiB |
| uniform noise 128³ | 764,693 | 0.27 s | 1.4 s | 281 MiB |
| uniform noise 36⁴ | 804,250 | 0.63 s | 5.5 s | 677 MiB |

In 0.1.1 the two planar sweeps can run concurrently even with one worker requested.

## Options

| Option | uniform noise 1024² | bonsai 128³ | uniform noise 96³ | uniform noise 20⁴ |
| --- | ---: | ---: | ---: | ---: |
| Default | 66 ms, 103 MiB | 81 ms, 129 MiB | 0.13 s, 147 MiB | 71 ms, 96 MiB |
| `maxdim=0` | 53 ms, 87 MiB | 29 ms, 102 MiB | 40 ms, 83 MiB | 12 ms, 51 MiB |
| `top_dim=True` | 0.11 s, 139 MiB | 37 ms, 107 MiB | 49 ms, 90 MiB | 13 ms, 57 MiB |
| `periodic=True` | 70 ms, 104 MiB | 87 ms, 129 MiB | 0.13 s, 155 MiB | 0.25 s, 272 MiB |
| `coeff=3` | 67 ms, 102 MiB | 83 ms, 123 MiB | 0.12 s, 161 MiB | 90 ms, 114 MiB |
| `critical=False` | 69 ms, 102 MiB | 1.0 s, 311 MiB | 1.2 s, 252 MiB | 0.85 s, 165 MiB |

`coeff` and `critical` do not affect 2D input. In this 0.1.1 example,
the 2D top-dimensional shortcut took longer than computing both dimensions.
The [current implementation](concepts.md#top-dimensional-shortcut) uses
a dedicated planar sweep.

## Representative cycles

| Input | Intervals alone | With cycles | Cells in the cycles |
| --- | ---: | ---: | ---: |
| uniform noise 256² | 5 ms | 73 ms | 0.7 million |
| smoothed noise 1024², σ = 3 | 27 ms | 0.61 s | 2.2 million |
| uniform noise 48³ | 28 ms | 0.38 s | 3.2 million |
| smoothed noise 96³, σ = 3 | 29 ms | 0.67 s | 1.5 million |
| uniform noise 10⁴ | 8 ms | 0.19 s | 0.3 million |

## Several arrays

| Arrays of uniform noise | Loop over `compute_ph` | `compute_ph_batch` |
| --- | ---: | ---: |
| 256 images of 64² | 92 ms | 31 ms |
| 64 images of 256² | 0.28 s | 67 ms |
| 16 volumes of 48³ | 0.38 s | 85 ms |
| 24 volumes of 96³ | 2.8 s | 1.6 s |

## Zigzag persistence

| Masks | F₂ | F₃ |
| --- | ---: | ---: |
| 100 smooth frames of 256² | 0.33 s, 242 MiB | 0.35 s, 242 MiB |
| 16 smooth frames of 64³ | 0.44 s, 173 MiB | 0.44 s, 173 MiB |
| 12 frames of 24³, random masks | 3.1 s, 57 MiB | 3.4 s, 61 MiB |

`compute_zigzag` in 0.1.1 used one thread. The smooth frames are
`gaussian_random_field(shape, sigma=4) > 0`, with time as the first axis.

## Vectorizations

Time to vectorize the intervals of one input, with given ranges:

| Function | uniform noise 1024², 325,963 intervals | bonsai 128³, 48,222 intervals |
| --- | ---: | ---: |
| `compute_ph`, for comparison | 68 ms | 82 ms |
| `euler_curve`, from the image | 2 ms | 3 ms |
| `persistence_statistics` | 59 ms | 7 ms |
| `betti_curve` | 40 ms | 4 ms |
| `persistence_landscape` | 79 ms | 8 ms |
| `persistence_image` | 0.14 s | 21 ms |
| `create_PH_histogram_volume(stride=4)` | 43 ms | 5 ms |

## PyTorch losses

Forward and backward for one noisy `float32` image of probabilities, with PyTorch on
the CPU:

| Image, target | Intervals of the image | `TopologicalLoss` | `LandscapeLoss` | `WassersteinLoss` |
| --- | ---: | ---: | ---: | ---: |
| 64², mask | 965 | 2 ms | 3 ms | 3 ms |
| 256², mask | 16,132 | 8 ms | 11 ms | 39 ms |
| 64³, mask | 63,846 | 95 ms | 98 ms | 0.25 s |
| 64², another noisy image | 965 | — | 4 ms | 43 ms |
| 256², another noisy image | 16,132 | — | 15 ms | 24 s |

Forward and backward of `TopologicalLoss` for a batch of uniform noise. The default
computes one image at a time; the other columns pass a
[pool of workers](torch.md#choosing-the-number-of-workers) and set `n_threads`:

| Batch | Default | 4 workers × 1 thread | 8 workers × 1 thread | 2 workers × 4 threads |
| --- | ---: | ---: | ---: | ---: |
| 8 images of 128² | 16 ms | 10 ms | 8 ms | 11 ms |
| 8 images of 256² | 48 ms | 26 ms | 22 ms | 29 ms |
| 4 images of 512² | 0.11 s | 42 ms | — | 72 ms |
| 2 volumes of 48³ | 91 ms | — | — | 42 ms |
