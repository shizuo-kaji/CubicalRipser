# CubicalRipser 0.1.0 benchmarks

[Manual](README.md) · [Comparison tools](related-software.md) · [Thread settings](python-api.md#parallelism)

CubicalRipser 0.1.0 and both GUDHI 3.13.0 interfaces returned identical
persistence intervals for each input and [construction](concepts.md#v-and-t-constructions).
The fastest method depended on the input. On the 2D noise image with the
T-construction, GUDHI's `CubicalPersistence` took 87 ms and CubicalRipser
took 99 ms. CubicalRipser was fastest in the other three cases.

## Median time

| Input | V/T | CubicalRipser | CubicalRipser, `n_threads=1` | GUDHI `CubicalComplex` | GUDHI `CubicalPersistence` |
| --- | :---: | ---: | ---: | ---: | ---: |
| Uniform noise 1024² | V | 87 ms | 109 ms | 1,441 ms | 1,405 ms |
| Uniform noise 1024² | T | 99 ms | 123 ms | 1,747 ms | 87 ms |
| Bonsai CT 128³ | V | 179 ms | 611 ms | 5,590 ms | 5,225 ms |
| Bonsai CT 128³ | T | 142 ms | 523 ms | 6,410 ms | 6,427 ms |

The default V time on the bonsai volume varied across processes. Six
additional runs of five calls each gave medians of 150–160 ms. The table
reports the original 179 ms from the full comparison.

## Peak resident memory

Each measurement includes Python, imports, the input array and allocations
made across the warm-up and all five runs.

| Input | V/T | CubicalRipser | CubicalRipser, `n_threads=1` | GUDHI `CubicalComplex` | GUDHI `CubicalPersistence` |
| --- | :---: | ---: | ---: | ---: | ---: |
| Uniform noise 1024² | V | 226 MiB | 231 MiB | 403 MiB | 464 MiB |
| Uniform noise 1024² | T | 215 MiB | 221 MiB | 464 MiB | 237 MiB |
| Bonsai CT 128³ | V | 196 MiB | 226 MiB | 1,681 MiB | 1,815 MiB |
| Bonsai CT 128³ | T | 161 MiB | 195 MiB | 1,759 MiB | 1,857 MiB |

## Persistence intervals

We compared the sorted birth and death values in every degree over F₂,
including repeated and essential intervals. The counts below use the
original values, including ties.

| Input | V/T | H₀ | H₁ | H₂ |
| --- | :---: | ---: | ---: | ---: |
| Uniform noise 1024² | V | 210,347 | 116,183 | — |
| Uniform noise 1024² | T | 116,606 | 208,798 | — |
| Bonsai CT 128³ | V | 8,207 | 25,117 | 14,898 |
| Bonsai CT 128³ | T | 2,332 | 21,220 | 30,588 |

## Measurement conditions

- Apple M2, 8 CPU cores, 24 GiB RAM. The one-minute load average went
  from 4.52 to 4.12 during the CubicalRipser and `CubicalComplex` runs
  and from 4.72 to 4.27 during the `CubicalPersistence` runs.
- CPython 3.12.12, NumPy 2.3.1, CubicalRipser 0.1.0 from PyPI and
  GUDHI 3.13.0 with scikit-learn 1.7.2. Each timing uses a fresh process.
  We ran the methods sequentially and report the median of five calls
  after one warm-up in each process.
- Timing starts with the same C-contiguous `float64` array in memory
  and includes conversion to sorted diagrams by degree. Imports, file
  I/O, process startup and barcode checks are outside the timer.
  CubicalRipser uses the native `computePH` or `computePH_T` binding.
  Both GUDHI interfaces use vertices for V and top-dimensional cells
  for T. The scikit-learn transformer `CubicalPersistence` uses a
  specialized algorithm for the 2D T case.
- The first CubicalRipser column uses the default worker count.
  `CRIPSER_NUM_THREADS=1` limits worker parallelism in the second.
  The 2D algorithm still runs the H₀ and H₁ sweeps on two threads.
  GUDHI uses its defaults for threading.
- The comparison checks intervals only. Equal-valued cells can give
  different choices of creator or destroyer. No representative
  cycles were requested. These measurements apply to the two inputs and
  APIs shown here. Other algorithms, hardware and input distributions
  can give different results.

## Reproduce the comparison

From a checkout containing the `v0.1.0` tag, use a fresh directory so that
Python loads the installed wheel. The following shell commands use Python
3.12 and the [comparison helpers from the release](https://github.com/shizuo-kaji/CubicalRipser/blob/v0.1.0/demo/compare/detailed.py).

```bash
work=$(mktemp -d)
git archive v0.1.0 demo | tar -x -C "$work"
cd "$work"
python3.12 -m venv env
. env/bin/activate
python -m pip install numpy==2.3.1 cripser==0.1.0 gudhi==3.13.0 scikit-learn==1.7.2
python - <<'PY'
from pathlib import Path
from demo.compare.samples import prepare_sample
prepare_sample(Path("sample/bonsai128.npy"), Path("sample"))
PY
```

The [bonsai CT scan](https://klacansky.com/open-scivis-datasets/) is
credited to volvis.org and S. Roettger, VIS, University of Stuttgart,
via Open SciVis Datasets. The helper samples every second voxel along
each axis of the 256³ scan. The SHA-256 of the measured `bonsai128.npy`
was `5b728b9e24135b45c34fa219059cba80949f723ddf63d51021448f0e28cec0e7`.

Save the following as `measure.py` in the same directory.

```python
import sys
from statistics import median
import numpy as np
from demo.compare.detailed import (
    _gudhi_diagrams, _gudhi_sklearn_diagrams, _ours_diagrams,
    _peak_rss_mib, _time_call,
)

def data(case):
    if case == "noise":
        return np.random.default_rng(107).random((1024, 1024))
    return np.load("sample/bonsai128.npy")

case, construction, method = sys.argv[1:]
a = data(case)
args = (construction, a.ndim - 1)
methods = {
    "cripser": _ours_diagrams,
    "gudhi": _gudhi_diagrams,
    "sklearn": _gudhi_sklearn_diagrams,
}
if method in ("check", "check_sklearn"):
    ours = _ours_diagrams(a, *args)
    reference = "gudhi" if method == "check" else "sklearn"
    theirs = methods[reference](a, *args)
    assert len(ours) == len(theirs) == a.ndim
    for x, y in zip(ours, theirs):
        np.testing.assert_array_equal(x, y)
    print(case, construction, "intervals by degree", [len(x) for x in ours])
else:
    compute = methods[method]
    times = _time_call(lambda x: compute(x, *args), a, runs=5, warmup=1)
    print(case, construction, method, median(times), _peak_rss_mib(), times)
```

The first loop compares both CubicalRipser worker settings with
`CubicalComplex`. The second compares the default setting with
`CubicalPersistence`. Each timing line reports the median in milliseconds,
peak RSS in MiB and all five times in milliseconds.

```bash
set -e
unset CRIPSER_NUM_THREADS CRIPSER_CRITICAL
for case in noise bonsai; do
    for f in V T; do
        python measure.py "$case" "$f" check
        CRIPSER_NUM_THREADS=1 python measure.py "$case" "$f" check
        python measure.py "$case" "$f" cripser
        CRIPSER_NUM_THREADS=1 python measure.py "$case" "$f" cripser
        python measure.py "$case" "$f" gudhi
    done
done

for case in noise bonsai; do
    for f in V T; do
        python measure.py "$case" "$f" check_sklearn
        python measure.py "$case" "$f" sklearn
    done
done
```
