# CubicalRipser 0.1.0 benchmarks

[Manual](README.md) · [Comparison tools](related-software.md) · [Thread settings](python-api.md#parallelism)

The two Python packages gave exactly the same persistence intervals for
each input and construction. The comparison includes multiplicities and
essential intervals in every degree over F₂. The V and T constructions
use different [connectivity conventions](concepts.md#v-and-t-constructions).

| Input | Construction | Intervals by degree, starting at H₀ | CubicalRipser | CubicalRipser, `n_threads=1` | GUDHI |
| --- | :---: | --- | ---: | ---: | ---: |
| Uniform noise 1024² | V | 210,347 / 116,183 | 94 ms | 122 ms | 1,933 ms |
| Uniform noise 1024² | T | 116,606 / 208,798 | 91 ms | 121 ms | 2,313 ms |
| Bonsai CT 128³ | V | 8,207 / 25,117 / 14,898 | 154 ms | 593 ms | 7,251 ms |
| Bonsai CT 128³ | T | 2,332 / 21,220 / 30,588 | 144 ms | 518 ms | 8,489 ms |

Peak resident memory in each process includes Python, imports, the input
array and allocations made across the warm-up and all five runs.

| Input | Construction | CubicalRipser | CubicalRipser, `n_threads=1` | GUDHI |
| --- | :---: | ---: | ---: | ---: |
| Uniform noise 1024² | V | 227 MiB | 255 MiB | 399 MiB |
| Uniform noise 1024² | T | 228 MiB | 250 MiB | 450 MiB |
| Bonsai CT 128³ | V | 188 MiB | 247 MiB | 1,541 MiB |
| Bonsai CT 128³ | T | 167 MiB | 190 MiB | 1,644 MiB |

## Measurement conditions

- Apple M2, 8 CPU cores, 24 GiB RAM
- CPython 3.12.12, NumPy 2.3.1, CubicalRipser 0.1.0 from PyPI and
  GUDHI 3.11.0. Each table entry uses a fresh process. The times are
  medians of five calls after one warm-up in that process. The two
  libraries ran sequentially.
- Timing starts with the same C-contiguous `float64` array in memory
  and includes conversion to sorted diagrams by degree. Imports, file
  I/O, process startup and barcode checks are outside the timer.
  CubicalRipser uses the native `computePH` or `computePH_T` binding.
  GUDHI uses `CubicalComplex` with vertices or top-dimensional cells.
- The first CubicalRipser column uses the default worker count.
  `CRIPSER_NUM_THREADS=1` limits worker parallelism in the second.
  The 2D algorithm still runs the H₀ and H₁ sweeps on two threads.
  GUDHI uses its defaults for threading.
- The comparison uses the original values, including ties, and checks
  sorted birth/death pairs. Different choices of creator or destroyer
  among equal-valued cells are outside this check. No representative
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
python -m pip install numpy==2.3.1 cripser==0.1.0 gudhi==3.11.0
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
    _gudhi_diagrams, _ours_diagrams, _peak_rss_mib, _time_call,
)

def data(case):
    if case == "noise":
        return np.random.default_rng(107).random((1024, 1024))
    return np.load("sample/bonsai128.npy")

case, construction, method = sys.argv[1:]
a = data(case)
args = (construction, a.ndim - 1)
if method == "check":
    ours = _ours_diagrams(a, *args)
    theirs = _gudhi_diagrams(a, *args)
    assert len(ours) == len(theirs) == a.ndim
    for x, y in zip(ours, theirs):
        np.testing.assert_array_equal(x, y)
    print(case, construction, "intervals by degree", [len(x) for x in ours])
else:
    compute = {"cripser": _ours_diagrams, "gudhi": _gudhi_diagrams}[method]
    times = _time_call(lambda x: compute(x, *args), a, runs=5, warmup=1)
    print(case, construction, method, median(times), _peak_rss_mib(), times)
```

Run the commands below in the activated environment. Each timing line
reports the median in milliseconds, peak RSS in MiB and all five times
in milliseconds.

```bash
set -e
unset CRIPSER_NUM_THREADS CRIPSER_CRITICAL
for case in noise bonsai; do
    for f in V T; do
        python measure.py "$case" "$f" check
        python measure.py "$case" "$f" cripser
        CRIPSER_NUM_THREADS=1 python measure.py "$case" "$f" cripser
        python measure.py "$case" "$f" gudhi
    done
done
```
