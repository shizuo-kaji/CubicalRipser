# Installation

[Manual](README.md) · Next: [Python API](python-api.md)

## Python package

For the published release, use Python 3.9 or later in a virtual environment.
NumPy is the only required runtime dependency. Run the import check outside
any CubicalRipser checkout so that Python finds the installed package.

```bash
python -m pip install cripser
python -c "import cripser; print(cripser.__version__, cripser.__file__)"
```

See the [PyPI files](https://pypi.org/project/cripser/#files) for available
wheels. The [wheel configuration](../pyproject.toml) targets Linux and macOS
(x86-64 and ARM64) and Windows (x86-64). CPython 3.9–3.11 each have their
own wheels. The `cp312-abi3` wheel also works on newer CPython interpreters
that support that ABI.

If pip finds no compatible wheel, it tries to build the published source
distribution. To request that build explicitly, use
`python -m pip install --no-binary cripser cripser` in a fresh environment.

To reproduce the benchmarks or try the [changes planned for 0.2.0](release-notes.md#unreleased),
[install the checkout](#build-from-source). The [command-line programs](#build-the-command-line-programs)
and [C library](c-api.md) are separate builds.

## Optional dependencies

Choose the packages for the features you use.

| Feature | Packages to install with `python -m pip install ...` |
| --- | --- |
| Plotting diagrams and cycles | `matplotlib` |
| Ordinary image files | `Pillow` |
| DICOM / NRRD | `pydicom` / `pynrrd` |
| Distance transforms | `scipy` |
| Automatic thresholding and rescaling | `scikit-image` |
| Geodesic transforms | `scikit-fmm` |
| Differentiable PH | `torch` |
| Wasserstein distance and loss | `torch POT` (POT is imported as `ot`) |
| GUDHI comparisons | `gudhi`, plus `scikit-learn` for the transformer benchmark |
| Tests and Python coverage | `pytest pytest-cov` |

The Python CLI helper `demo/cr.py` reads NumPy arrays with the base installation.
Install the packages above for the image formats and transforms you select.
Install `tqdm` to display a progress bar during batch processing.
The [benchmark guide](../demo/benchmarks/README.md) lists the additional
packages and data for each experiment.

## Build from source

Use a C++17 compiler (GCC, Clang or MSVC) and the development headers for
your Python interpreter. On Windows, install Visual Studio Build Tools
with **Desktop development with C++** and a Windows SDK. Use an x64
toolchain with x64 Python. The CMake build sets `/Zc:lambda` and `/utf-8`
for MSVC.

For an editable installation, activate a virtual environment and run
the following commands. To reproduce a particular revision, switch to
that tag or commit before installing and record the output of `git rev-parse HEAD`.

```bash
git clone https://github.com/shizuo-kaji/CubicalRipser.git
cd CubicalRipser
python -m pip install -e .
python -c "import cripser; print(cripser.__version__, cripser.__file__)"
```

An editable install lets Python use the checkout directly. For a regular
installation, use `python -m pip install .` in place of the editable install.
In a virtual environment, `python -I tests/test_wheel_smoke.py` then checks
both constructions against known intervals without importing the checkout.

By default pip installs build dependencies in an isolated environment.
For repeated local builds and [tests](../CONTRIBUTING.md#running-tests-and-coverage),
install those dependencies in the active environment once.

```bash
python -m pip install "setuptools>=77.0.3" wheel "cmake>=3.26" "nanobind>=2.0" numpy
python -m pip install -e . --no-build-isolation
```

Repeat the editable install after changing C++ sources, headers or
`CMakeLists.txt`. Restart any Python process that loaded the old extension.
The extension records a [source digest](../cmake/source_digest.cmake).
In a checkout, `import cripser` raises `ImportError` if the digest differs.
The tests can rebuild a missing or outdated extension when the build
dependencies are available.

## Build the command-line programs

The two command-line programs need only CMake ≥ 3.26 and a C++17 compiler.
Run these commands from the repository root to build without Python or nanobind.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_PYTHON=OFF
cmake --build build --config Release --parallel
```

The executables are `build/cubicalripser` (V-construction) and
`build/tcubicalripser` (T-construction). Multi-configuration generators such as
Visual Studio normally put the `.exe` files in `build/Release/`. In
PowerShell, try `.\build\Release\cubicalripser.exe --help`.

To install both programs under a local prefix, run the following command.

```bash
cmake --install build --config Release --prefix "$HOME/.local"
```

This puts both programs in `$HOME/.local/bin` and the license files in
`$HOME/.local/share/licenses/cripser`. Add the `bin` directory to your
`PATH` to run `cubicalripser --help` and `tcubicalripser --help` from anywhere.
Try the [diagonal connectivity example](cli.md#basic-usage) with a CSV file.

For a shared library and header, also pass `-DBUILD_C_API=ON` at configure
time. Its [smoke test](c-api.md#build-and-test) needs a C compiler.
Use `-DBUILD_TESTING=OFF` to omit the test.

CMake builds the Python extension by default in a fresh build directory.
To enable it again in the same directory, install the Python build dependencies
above and reconfigure with `-DBUILD_PYTHON=ON`. If needed, select the
interpreter with `-DPython_EXECUTABLE=/path/to/python`.

Use a Release build for performance measurements. The legacy `make all`
in `src/` builds standalone programs without the source digest required by
the CLI tests.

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
| Python imports an unexpected version | Inspect `cripser.__file__`. A checkout in the current directory takes precedence over a regular installation. |
| `import cripser` fails after source edits | Rebuild the extension with the editable-install command above and restart Python. |
| CMake cannot locate nanobind | Install nanobind into the interpreter selected by CMake, or use `-DBUILD_PYTHON=OFF` for the CLI alone. |
| A helper reports a missing module | Install the corresponding optional dependency from the table. |

Continue with the [Python quickstart](python-api.md#first-computation) or
[CLI examples](cli.md#basic-usage).
