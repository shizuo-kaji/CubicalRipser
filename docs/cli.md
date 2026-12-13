# Command-line usage

[Manual](README.md) · Previous: [Python API](python-api.md) · Next: [Input and output](io.md)

## Basic usage

[Build the executables](installation.md#build-the-command-line-programs) and
create example inputs with [`cripser.datasets`](python-api.md#synthetic-arrays):

```python
import numpy as np
from cripser import datasets

np.save("sphere.npy", datasets.sphere((32, 32, 32)))        # one long H₂ bar
np.save("sphere4d.npy", datasets.sphere((12, 12, 12, 12)))  # one long H₃ bar
np.save("field.npy", datasets.gaussian_random_field((128, 128), seed=0))
```

Then run these commands from the repository root:

```bash
./build/cubicalripser --maxdim 2 --output out.csv sphere.npy
./build/tcubicalripser --maxdim 2 --output out_t.csv sphere.npy
./build/cubicalripser --maxdim 3 --output ph4d.npy sphere4d.npy
```

The binary selects the construction: there is no `--filtration` option in the
C++ CLI. Input file extensions select the loader; see [formats](io.md#cli-input-formats).

## Options

| Option | Meaning / default |
| --- | --- |
| `--help`, `-h` | Show supported options. |
| `--maxdim k`, `-m k` | Compute through homology dimension `k`; default 3, bounded by input dimension minus one (by the input dimension with `--periodic`). |
| `--threshold t`, `-t t` | Include cells with birth below the threshold; default `DBL_MAX`. Classes still alive at `t` are reported with death `t` and no destroyer. |
| `--print`, `-p` | After the computation, print the persistence pairs to stdout, one per line, with the locations of the output file. |
| `--output FILE`, `-o FILE` | Output filename; default `output.csv`. Use `none` to suppress file creation. |
| `--location yes\|none`, `-l yes\|none` | Include or omit coordinates in CSV output; default `yes`. |
| `--embedded`, `-e` | Use the [Alexander-dual embedded convention](concepts.md#alexander-duality-and-embedding). |
| `--top_dim` | Use the [top-dimensional shortcut](concepts.md#top-dimensional-shortcut). |
| `--periodic` | Identify the two ends of every axis: compute on a torus; see [periodic boundaries](concepts.md#periodic-boundaries). Selected axes only are available in Python. |
| `--threads n` | Worker count for scans and sorting on the dedicated 1D/2D path, and for 3D/4D input without periodic axes. The default, 0, selects the count automatically; 1 runs on one thread. |
| `--no-critical` | Compute 3D/4D input by reducing every cell, on one thread, instead of [from its critical cells](#computation-from-critical-cells) (the default, `--critical`). The output does not change. |
| `--verbose`, `-v` | Additional computation details. |

Advanced reduction settings (the cache settings apply only where every cell is
reduced: with `--no-critical` or `--periodic`):

| Option | Meaning / default |
| --- | --- |
| `--algorithm link_find`, `-a ...` | H₀ method; `link_find` (union-find) is the only one. |
| `--cache_size n`, `-c n` | Maximum cached reduced columns; default `2^31`. |
| `--min_recursion_to_cache n`, `-mc n` | Minimum recursion count for caching; default 0. |

The dimension, cache settings and thread count take whole numbers.
For example, `--maxdim 0.9` and `--maxdim 1oops` both produce an error.
The threshold also accepts floating-point values such as `1.5e2` and `inf`.
Neither the threshold nor any input value may be NaN: the programs exit with
an error instead, which gives the index of a NaN value. See
[missing values](concepts.md#missing-values).

Measure workload-specific time and memory before changing advanced settings.
`--threads 0` respects `CRIPSER_NUM_THREADS`. When the dedicated 2D path
computes both H₀ and H₁, it runs them concurrently even with `--threads 1`.
See the [Python API](python-api.md#parallelism).

## Computation from critical cells

3D and 4D input is computed from its critical cells by default (`--critical`).
`--no-critical` selects the reduction of every cell that earlier versions
used. Both write the same pairs, with the same values and locations and in
the same order, for both constructions and any thread count.

Most cells of an image are paired with a neighbor of equal birth that the
values around them decide alone. One scan on `--threads` workers finds these
pairs, which have zero persistence and never reach the output. Only the
remaining critical cells are listed and sorted. H₀ and the top dimension then
come from union-find, and the dimensions in between from a matrix reduction
that all workers share.

`--threads` gives the worker count: every core by default (`--threads 0`), and
one with `--threads 1`. Every cell is reduced, on one thread, with `--no-critical`, and in any
case with `--periodic`, when the padded grid has 2³² or more points, and when
one dimension has 2³¹ or more critical cells; `--cache_size` and
`--min_recursion_to_cache` apply only there. 1D and 2D input take their own
path, and so does `--top_dim` when every axis has length more than 1. In
Python, `critical=False` selects the reduction of every cell, and `n_threads`
gives the worker count. The environment variable `CRIPSER_CRITICAL` overrides
`--critical`, `--no-critical` and `critical`, for both programs and the Python
functions: `1` selects the computation from critical cells, and `0` the
reduction of every cell. It is read once per process, the first time it is
needed, as is `CRIPSER_NUM_THREADS`; in Python, set them before the first
computation.

## Output files

| Filename | Contents |
| --- | --- |
| `*.csv` | Headerless rows of dimension, birth, death, and coordinates (unless `--location none`). |
| `*.npy` | A full 9- or 11-column table, including coordinates even with `--location none`. |
| Other extension, e.g. `*.diagram` | DIPHA-style persistence binary with dimension and endpoints; no coordinates. |
| `none` | No output file; console messages may still be printed. |

Raw CLI output uses `DBL_MAX` for essential deaths, or the threshold `t` when
one is given. See [output semantics](concepts.md) before filtering or plotting
the result.

```bash
./build/cubicalripser --print --location none --output pairs.csv field.npy
./build/cubicalripser --output none sphere.npy
```

## Python helper script

[`demo/cr.py`](../demo/cr.py) combines loading, preprocessing, and computation.
It accepts a file or a directory of slices and selects V/T using `--filtration`.
NumPy input works with the base installation. Other formats and transforms
use the corresponding [optional dependencies](installation.md#optional-dependencies).

```bash
python demo/cr.py -h
python demo/cr.py field.npy -o ph.csv
python demo/cr.py sphere.npy --maxdim 2 --filtration T -o ph.npy
python demo/cr.py dicom/ --sort -it dcm -o ph.csv
python demo/cr.py slices/ -it png -o ph.csv
python demo/cr.py sphere.npy --negative -o ph.csv
```

Selected options are `--maxdim`, `--filtration V|T`, `--embedded`, `--top_dim`,
`--sort`, `-it EXT`, `-o FILE`, `--negative`, `--transform`, `--threshold`, and
`--threshold_upper_limit`. The helper's thresholds control preprocessing;
they are distinct from the C++ CLI's filtration cutoff. Consult `-h` for the
full script interface.

CSV output includes a header. CubicalRipser writes the full table with coordinates;
the GUDHI backend (`--software gudhi`) writes `dim,birth,death`.
In batch mode, for example `--batch 4 -it npy --filtration T`, the helper applies
the selected preprocessing and computation to each input. A NumPy input `name.npy` produces
`name.ph.npy`. Subsequent batch runs skip these diagrams.

For conversion without computing PH, use [demo/img2npy.py](io.md#conversion-script).
