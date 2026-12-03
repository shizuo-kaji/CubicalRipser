# Related software for cubical persistent homology

[Manual](README.md)

## Implementations in the batch comparison

The V-construction assigns image values to vertices. The T-construction
assigns them to pixels or voxels as top-dimensional cells. Diagonal contact
can therefore give different barcodes for the same array.
[Construction conventions](concepts.md#v-and-t-constructions)

| Program | Reference | What the comparison runs | Upstream |
| --- | --- | --- | --- |
| cuCube | T | CUDA computation of finite H₀ and H₁ on 2D images, using PyTorch and a compiled CUDA extension. The project also provides a 1D notebook. | [Source](https://github.com/mglisse/cucube) · [Algorithm](https://doi.org/10.4230/LIPIcs.ESA.2026.5) |
| Cubicle | T | Streams raw grayscale data in chunks, simplifies slices with discrete Morse theory, and reduces the remaining boundary matrix. The adapter runs one worker on 2D and 3D uint8 inputs. Cubicle outputs finite intervals. | [Source](https://bitbucket.org/hubwag/cubicle/) · [Algorithm](https://doi.org/10.4230/LIPIcs.SoCG.2023.60) |
| diamorse | V | Builds a discrete vector field for a 3D image in classic NetCDF format and extracts its persistence pairs. The adapter runs both native programs with simplification disabled. | [Source and usage](https://github.com/AppliedMathematicsANU/diamorse) |
| DIPHA | V | Computes lower-star persistence of grayscale images and can distribute reduction across MPI ranks. The adapter uses one rank and DIPHA binary image and diagram files. | [Source and file formats](https://github.com/DIPHA/dipha#file-formats) |
| GUDHI | V and T | Builds a `CubicalComplex` from vertex values (V) or top-dimensional cell values (T). The adapter runs both constructions on 2D and 3D arrays over F₂ and reads the intervals by degree. | [Source](https://github.com/GUDHI/gudhi-devel) · [Cubical complex reference](https://gudhi.inria.fr/python/latest/cubical_complex_ref.html) |
| HomCCube | V | Computes cubical persistence for bitmap filtrations using selectable caching strategies. The adapter uses the `requested` strategy and DIPHA binary files for 2D and 3D inputs. | [Source](https://bitbucket.org/tda-homcloud/homccube/) · [Author’s software page](https://i-obayashi.info/software.html) |
| Perseus | T | Perseus 6 reads NumPy arrays as top-cell intensities. It uses a planar algorithm for images and a discrete-gradient algorithm for volumes. The adapter selects F₂ and nonperiodic boundaries and reads both finite and essential intervals. | [Source](https://github.com/viditnanda/perseus) · [Manual and file formats](https://people.maths.ox.ac.uk/nanda/perseus/) |

## Run the comparison

From the repository root, build the Release CLIs and install the Python
package from the same checkout. NumPy is required, and the diamorse input
writer uses SciPy. [Build and installation instructions](installation.md#build-from-source)

Use `python -m demo.compare software` for the multi-program Markdown report.
The `gudhi` subcommand runs the detailed correctness and timing suite, including
creator/destroyer checks, in-process timings and comparisons against a reference CSV.

```bash
python -m demo.compare software
python -m demo.compare software --input sample/bonsai128.npy \
  --tools cubicle diamorse dipha gudhi homccube perseus --runs 3 --warmup 1 \
  --report demo/logs/bonsai-software.md
```

Both comparison commands create a missing `sample/bonsai128.npy` or
`sample/bonsai256.npy` on first use. They load the [bonsai CT volume](python-api.md#downloaded-volumes)
with `cripser.datasets.fetch("bonsai")`, taking every second voxel along each
axis for the 128³ sample or keeping the full 256³ volume. Later runs reuse the
saved NumPy file. Downloading and preparing the sample happen before timing.

The default run compares all seven programs on a seeded 2D image and 3D volume and writes
`demo/logs/software-comparison.md`. Repeat `--input` to supply several NumPy
arrays. Inputs must have integral intensities in [0, 255] so all programs see
the same filtration. `--tools gudhi` runs both V and T. Use `gudhi-v` or
`gudhi-t` to select one. The report records input shapes, hashes, software versions or revisions,
median wall time, peak resident memory on Linux/macOS, and the time relative to
the matching CubicalRipser CLI.

A match requires the same multiset of positive-length intervals in every
degree, including duplicates. For DIPHA, GUDHI, HomCCube, Perseus and diamorse the comparison
also checks essential births and infinite deaths. For Cubicle and cuCube it
compares the finite barcode. A mismatch reports how many intervals are missing
or extra and gives an example. Coordinates and cycle representatives are
outside this comparison.

Each timed process reads its own input and writes its diagram. Preparing input
files and checking the result happen outside that timing. For GUDHI, each timed
Python process imports NumPy and GUDHI, reads the image, computes persistence
and writes the intervals. For cuCube, timing includes Python and PyTorch
startup, host/device transfers and saving the
diagram. A warm-up lets the extension compile before the measured runs.
GPU device memory is outside the process RSS measurement. For diamorse, the
wall time spans both stages and RSS uses their larger peak.

Cubicle normally keeps its generated signature list, `configs_3.txt`, in its
working directory. The first warm-up creates the list for an input. Later
trials receive a copy before timing starts and write their own diagrams in
fresh directories. Use `--warmup 0` to include signature-list generation in
every measured trial.

A missing executable or CUDA device produces a `SKIP` with a reason. An
unsupported input dimension is marked `N/A`. The command returns nonzero on a
mismatch, execution error or a run with zero external comparisons. Add
`--require-all` to also fail on skipped applicable tools.

## Prepare the external programs

Install GUDHI in the Python environment used to run the comparison.

```bash
python -m pip install gudhi
```

For source checkouts, the driver looks in `internal_notes/other_software/`, then in a top-level
`other_software/`. Pass `--software-dir DIR` for another location and
`--cli-dir DIR` to select the CubicalRipser binaries. To populate a fresh
workspace on a Unix-like system, run the following from the repository root.

```bash
S=internal_notes/other_software
mkdir -p "$S"
git clone https://github.com/mglisse/cucube.git "$S/cocube"
git clone https://bitbucket.org/hubwag/cubicle.git "$S/cubicle"
git clone https://github.com/AppliedMathematicsANU/diamorse.git "$S/diamorse"
git clone https://github.com/DIPHA/dipha.git "$S/dipha"
git clone https://bitbucket.org/tda-homcloud/homccube.git "$S/homccube"
git clone https://github.com/viditnanda/perseus.git "$S/perseus"
```

The cuCube checkout uses the historical local directory name `cocube`. Its
2D pipeline requires a CUDA-capable GPU, CUDA-enabled PyTorch, the CUDA toolkit
and Ninja. PyTorch builds the extension on first use. The following commands
build the native CPU programs. DIPHA needs MPI compiler wrappers. HomCCube
needs Boost headers on the compiler's include path. Perseus 6 needs a
C++17 compiler with 128-bit integer support.

```bash
cmake -S "$S/cubicle" -B "$S/cubicle/build" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build "$S/cubicle/build" --config Release --target Cubicle -j

cmake -S "$S/dipha" -B "$S/dipha/build" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_C_COMPILER=mpicc -DCMAKE_CXX_COMPILER=mpicxx
cmake --build "$S/dipha/build" --config Release --target dipha -j

mkdir -p "$S/homccube/build"
c++ -O3 -DNDEBUG -std=c++14 "$S/homccube/cr.cpp" -o "$S/homccube/build/cr"

make -B -C "$S/diamorse/src/main" BINDIR=../../bin/native \
  ../../bin/native ../../bin/native/VectorField ../../bin/native/PersistencePairs

make -C "$S/perseus"
```

For an existing checkout, inspect its local changes, update its default branch
with `git pull --ff-only`, then rebuild the corresponding program.
