# Command-line usage

[Manual](README.md) · Previous: [Python API](python-api.md) · Next: [Input and output](io.md)

## Basic usage

[Build the executables](installation.md#build-the-command-line-programs) or
[unpack a workflow build](installation.md#download-a-workflow-build).
The examples use `./build/` from the repository root. Use `./bin/` from an
unpacked archive, or omit the prefix if the programs are on your `PATH`.

To compare the two constructions without Python, save the following image as
`diagonal.csv`.

```csv
0,1
1,0
```

```bash
./build/cubicalripser --maxdim 0 --threshold 2 --location none --output v.csv diagonal.csv
./build/tcubicalripser --maxdim 0 --threshold 2 --location none --output t.csv diagonal.csv
```

In V, the two minima merge at 1, giving a row `0,0,1` in `v.csv`. In T, the
two squares touch at a corner, so they are connected at birth. Both files
contain `0,0,2` for the component still alive at the threshold.

### NumPy volumes

With the Python package installed, create larger inputs with
[`cripser.datasets`](python-api.md#synthetic-arrays).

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
| `--threads n` | Worker count. 0 (default) uses every core, 1 one thread. See [computation from critical cells](#computation-from-critical-cells). |
| `--no-critical` | Reduce every cell of 3D/4D input, with the matrix reduction on one thread, instead of computing [from its critical cells](#computation-from-critical-cells) (the default, `--critical`). The output is the same. |
| `--coeff p` | Coefficients in F_p for a prime p below 2³¹; default 2. See [coefficient fields](concepts.md#coefficient-fields). |
| `--verbose`, `-v` | Additional computation details. |

Advanced reduction settings (the cache settings apply only where every cell is
reduced: with `--no-critical`, or for 1D input with `--periodic`):

| Option | Meaning / default |
| --- | --- |
| `--algorithm link_find`, `-a ...` | H₀ method; `link_find` (union-find) is the only one. |
| `--cache_size n`, `-c n` | Maximum cached reduced columns; default `2^31`. |
| `--min_recursion_to_cache n`, `-mc n` | Minimum recursion count for caching; default 0. |

The dimension, cache settings, thread count and `--coeff` take whole numbers.
For example, `--maxdim 0.9` and `--maxdim 1oops` both produce an error.
The threshold also accepts floating-point values such as `1.5e2` and `inf`.
Neither the threshold nor an input value may be NaN; the error gives the
index of a NaN value. See [missing values](concepts.md#missing-values).

Measure workload-specific time and memory before changing advanced settings.
`--threads 0` respects `CRIPSER_NUM_THREADS`. When the dedicated 2D path
computes both H₀ and H₁, it runs them concurrently even with `--threads 1`.
See the [Python API](python-api.md#parallelism).

## Computation from critical cells

By default, 3D and 4D input is computed from its critical cells. Most cells
pair with a neighbor of equal birth; these pairs have zero persistence and
never reach the output. One parallel scan finds them, and only the remaining
critical cells are sorted. H₀ and the top dimension come from union-find, the
dimensions in between from a matrix reduction shared by all workers. The
output is the same as reducing every cell: the same pairs, values, locations
and order, for both constructions and any thread count.

| Setting | Effect |
| --- | --- |
| `--threads n`, Python `n_threads` | Worker count: 0 (default) uses every core, 1 one thread. |
| `--no-critical`, Python `critical=False` | Reduce every cell, with the matrix reduction on one thread. |
| `CRIPSER_CRITICAL=1` or `0` | Overrides the flag and the keyword, in both programs and in Python. |
| `CRIPSER_NUM_THREADS=n` | Limits the worker count of `--threads 0`. |

Every cell is reduced anyway when the padded grid has 2³² − 1 points or more,
and when one dimension has 2³¹ critical cells or more. Periodic axes make no
difference to this, except that periodic 1D input is always reduced so.
1D and 2D input have their own paths, and `--top_dim` its
[shortcut](concepts.md#top-dimensional-shortcut) where it applies, which uses
the critical cells of the dual grid with four or more workers. The
environment variables are read once per process, the first time they are
needed; in Python, set them before the first computation.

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
