# Command-line usage

[Manual](README.md) · Previous: [Python API](python-api.md) · Next: [Input and output](io.md)

## Basic usage

[Build the executables](installation.md#build-the-command-line-programs) or
[unpack a workflow build](installation.md#download-a-workflow-build).
The examples use `./build/` from the repository root. For a Visual Studio
build, use `.\build\Release\cubicalripser.exe` and
`.\build\Release\tcubicalripser.exe`. Use `./bin/` from an unpacked
archive, or omit the prefix if the programs are on your `PATH`.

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

Run both constructions on the sphere and save the 4D result as a NumPy table.

```bash
./build/cubicalripser --maxdim 2 --output out.csv sphere.npy
./build/tcubicalripser --maxdim 2 --output out_t.csv sphere.npy
./build/cubicalripser --maxdim 3 --output ph4d.npy sphere4d.npy
```

The executable selects the construction. The C++ CLI accepts one
[input file](io.md#cli-input-formats) per invocation. The
[Python helper](#python-helper-script) below accepts `--filtration` and
can stack several files into a volume.

## Options

| Option | Meaning / default |
| --- | --- |
| `--help`, `-h` | Show supported options. |
| `--maxdim k`, `-m k` | Compute through homology dimension `k` (default 3). For a d-dimensional array the bound is d − 1, or d with `--periodic`. |
| `--threshold t`, `-t t` | Include cells with filtration value strictly below `t` (default `DBL_MAX`). Surviving classes have death `t` and no destroyer. |
| `--print`, `-p` | Print pairs with coordinates to stdout, even with `--location none`. |
| `--output FILE`, `-o FILE` | Write to `FILE` (default `output.csv`). Use `none` to suppress file creation. |
| `--location yes\|none`, `-l yes\|none` | Include or omit coordinates in CSV output (default `yes`). |
| `--embedded`, `-e` | Use the [Alexander-dual embedded convention](concepts.md#alexander-duality-and-embedding). |
| `--top_dim` | Keep only degree d − 1, even on a torus. Overrides `--maxdim` and uses the [shortcut](concepts.md#top-dimensional-shortcut) when applicable. |
| `--periodic` | Identify the ends of every axis. Each axis needs at least two entries. To select [periodic axes](concepts.md#periodic-boundaries) individually, use Python or the [C API](c-api.md#input-and-options). |
| `--threads n` | Request `n` workers. The default 0 selects workers automatically. Two planar sweeps can overlap at 1. |
| `--critical`, `--no-critical` | Choose the default [critical-cell computation](#computation-from-critical-cells) or full reduction for 3D/4D input. |
| `--coeff p` | Coefficients in F_p for a prime p below 2³¹ (default 2). See [coefficient fields](concepts.md#coefficient-fields). |
| `--verbose`, `-v` | Additional computation details. |

The following settings control H₀ and caching. Caching applies only to
the full reduction, including periodic 1D input.

| Option | Meaning / default |
| --- | --- |
| `--algorithm link_find`, `-a ...` | Only `link_find` (union-find) is accepted. |
| `--cache_size n`, `-c n` | Maximum cached reduced columns (default `2^31`). |
| `--min_recursion_to_cache n`, `-mc n` | Minimum recursion count for caching (default 0). |

The dimension, cache settings, thread count and `--coeff` take whole numbers.
For example, `--maxdim 0.9` and `--maxdim 1oops` both produce an error.
The threshold accepts floating-point values such as `1.5e2`. Passing
`inf` selects the default cutoff. The program rejects NaN in the threshold
or the input. See [missing values](concepts.md#missing-values).

Measure workload-specific time and memory before changing advanced settings.
`--threads 0` respects `CRIPSER_NUM_THREADS`. When the dedicated 2D path
computes both H₀ and H₁, it can run them concurrently even with `--threads 1`.
See the [Python API](python-api.md#parallelism).

## Computation from critical cells

By default, 3D and 4D input is computed from its critical cells. Most cells
pair with a neighbor of equal birth. These pairs have zero persistence and
never reach the output. One parallel scan finds them, and only the remaining
critical cells are sorted. H₀ and the top dimension come from union-find, the
dimensions in between from a matrix reduction shared by all workers. The
two algorithms return the same pairs, values, locations and row order for
both constructions and any thread count.

| Setting | Effect |
| --- | --- |
| `--threads n`, Python `n_threads` | For 3D/4D input, 0 allows all cores and 1 requests one worker. Small inputs may use fewer workers than requested. |
| `--no-critical`, Python `critical=False` | Reduce every cell, with the matrix reduction on one thread. |
| `CRIPSER_CRITICAL=1` or `0` | Overrides the flag and the keyword, in both programs and in Python. |
| `CRIPSER_NUM_THREADS=n` | Limits the worker count of `--threads 0`. |

The full reduction takes over when the padded grid has at least 2³² − 1
points or one dimension has at least 2³¹ critical cells. Periodic 1D input
also uses the full reduction. Nonperiodic 1D and all 2D arrays have
[dedicated algorithms](python-api.md#parallelism). The 3D/4D
[top-dimensional shortcut](concepts.md#top-dimensional-shortcut) can use
critical cells on the dual grid when at least four workers are available.
Set environment variables before the first computation. The native code
reads each setting once per process.

## Output files

| Filename | Contents |
| --- | --- |
| `*.csv` | Headerless rows of dimension, birth, death, and coordinates (unless `--location none`). |
| `*.npy` | A full 9- or 11-column table, including coordinates even with `--location none`. |
| Other extension, e.g. `*.diagram` | DIPHA-style persistence binary with dimension and endpoints only. |
| `none` | Suppress file output. Console messages still appear. |

Use lowercase `.csv` and `.npy` for output. For instance, `.CSV` selects
the binary format. For numerical comparisons use an output file. The
console rounds values and includes progress messages. The printed
computation time excludes reading and writing files and includes
`--print` output when requested.

Raw CLI output uses `DBL_MAX` for essential deaths. A finite threshold
truncates surviving intervals at that value. To compare a full table
with Python, use `cripser.compute_ph(image, inf_cutoff=False)` with the
same construction, dimensions and threshold. See [output semantics](concepts.md).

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
`--threshold_upper_limit`. The helper applies the thresholds only with
`--transform`, to select foreground pixels before computing the transform.
For a filtration cutoff, use the native CLI or Python's `compute_ph`.

CSV output starts with a commented header. CubicalRipser writes the full
table with coordinates and raw deaths. The GUDHI backend (`--software gudhi`)
writes `dim,birth,death` and uses infinity for essential deaths. It supports
both constructions and requires `--top_dim` and `--embedded` to be off.

Batch mode processes each matching file independently, searching recursively
under the input directories. This example uses four processes.

```bash
python demo/cr.py images/ --batch 4 -it npy --filtration T
```

Omit `-o` in batch mode.
A NumPy input `name.npy` produces `name.ph.npy`. Subsequent runs skip
`.ph.npy` as input but overwrite the diagrams. Other formats, such as
`name.png`, produce `name.npy` alongside the input, replacing any existing
file of that name.

For conversion without computing PH, use [demo/img2npy.py](io.md#conversion-script).
