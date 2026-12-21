# Installation

[Manual](README.md) · Next: [Python API](python-api.md)

## Python package

Use Python 3.9 or later:

```bash
python -m pip install -U numpy cripser
```

Check the installation:

```bash
python -c "import cripser; print(cripser.__version__)"
```

If a compatible wheel is unavailable, build from source using the requirements
below:

```bash
python -m pip install --no-binary cripser cripser
```

Python 3.8 is no longer supported. Wheels built for CPython 3.12 use the stable
ABI and can serve newer compatible CPython versions; Python 3.9–3.11 use
version-specific wheels.

The [wheel workflow](../.github/workflows/build.yml) targets both x86-64 and
ARM64 (`aarch64`) on Linux. Each Linux runner installs the wheels it builds
and checks both constructions with C- and Fortran-ordered arrays. For a
specific release, check the [files on PyPI](https://pypi.org/project/cripser/#files).

## Optional dependencies

Install the dependencies for the features you use:

| Feature | Packages to install with `python -m pip install ...` |
| --- | --- |
| Plotting diagrams and cycles | `matplotlib` |
| Ordinary image files | `Pillow` |
| DICOM / NRRD | `pydicom` / `pynrrd` |
| Distance transforms | `scipy` |
| Automatic thresholding and rescaling | `scikit-image` |
| Geodesic transforms | `scikit-fmm` |
| Differentiable PH | `torch` |
| Wasserstein distance | `torch POT` (POT is imported as `ot`) |
| GUDHI plotting and comparisons | `gudhi` |
| Test runner | `pytest` |

The Python CLI helper `demo/cr.py` reads NumPy arrays with the base installation.
Install the packages above for the image formats and transforms you select.
Install `tqdm` to display a progress bar during batch processing.

## Build from source

To build the Python package, use a C++17 compiler (GCC, Clang, or MSVC) and
Python development headers. The package declares CMake ≥ 3.26 and
nanobind ≥ 2.0 as build dependencies.

```bash
git clone https://github.com/shizuo-kaji/CubicalRipser.git
cd CubicalRipser
python -m pip install .
```

`pip` installs build dependencies in an isolated build environment. For editable
development without build isolation, install them into the active environment:

```bash
python -m pip install 'setuptools>=77.0.3' wheel 'cmake>=3.26' 'nanobind>=2.0' numpy
python -m pip install -e . --no-build-isolation
```

## Build the command-line programs

The two command-line programs need only CMake ≥ 3.26 and a C++17 compiler.
Run these commands from the repository root to build without Python or nanobind.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_PYTHON=OFF
cmake --build build --config Release --parallel
```

The executables are `build/cubicalripser` (V-construction) and
`build/tcubicalripser` (T-construction). Multi-configuration generators such as
Visual Studio normally put the `.exe` files in `build/Release/`.

To install both programs under a local prefix, run the following command.

```bash
cmake --install build --config Release --prefix "$HOME/.local"
```

This puts both programs in `$HOME/.local/bin` and the license files in
`$HOME/.local/share/licenses/cripser`. Add the `bin` directory to your
`PATH` to run `cubicalripser --help` and `tcubicalripser --help` from anywhere.
Try the [diagonal connectivity example](cli.md#basic-usage) with a CSV file.

For a shared library and header, also pass `-DBUILD_C_API=ON` at configure
time. See the [C API](c-api.md) for usage and tests.

CMake builds the Python extension by default in a fresh build directory.
To enable it again in the same directory, install the Python build dependencies
above and reconfigure with `-DBUILD_PYTHON=ON`. If needed, select the
interpreter with `-DPython_EXECUTABLE=/path/to/python`.

Always use a Release build for performance measurements.
A legacy alternative is `make all` from `src/`; CMake is the canonical build.

### Download a workflow build

On GitHub, open **Actions → Build command-line programs and C API** and
select a successful manual run. Download the artifact matching your system
and architecture. The [workflow](../.github/workflows/cli.yml) builds for
Linux x86-64 and ARM64, macOS ARM64, and Windows x64. Unpack the archive
and run either program from `bin/`. The archive also contains the C API
and license files. Pull requests run the same checks without uploading archives.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| `import cripser` fails after source edits | Rebuild the extension with the editable-install command above. |
| CMake cannot locate nanobind | Install nanobind into the interpreter selected by CMake, or use `-DBUILD_PYTHON=OFF` for the CLI alone. |
| A helper reports a missing module | Install the corresponding optional dependency from the table. |

Continue with the [Python quickstart](python-api.md#first-computation) or
[CLI examples](cli.md#basic-usage).
