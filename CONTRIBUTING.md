# Contributing to CubicalRipser

For a bug report, include a small input or a seeded generator, the command
or Python call, the expected and observed output, and the package version
or Git revision. For unexpected persistence intervals, include the
[construction and boundary conditions](docs/concepts.md).

## Development setup

CubicalRipser consists of a C++17 core (`src/`), a C interface
(`include/cripser.h`), a `nanobind` Python extension, and a pure-Python API
(`cripser/`).

Start in the repository root with a virtual environment and the
[compiler and headers](docs/installation.md#build-from-source).
The main CI suite uses Python 3.12.

```bash
python -m pip install "setuptools>=77.0.3" wheel "cmake>=3.26" "nanobind>=2.0" numpy pytest pytest-cov
python -m pip install -e . --no-build-isolation
```

For the optional comparisons, image formats, transforms, plotting and
PyTorch tests, install the following packages as well. The suite reports
missing optional dependencies as skips.

```bash
python -m pip install torch POT gudhi matplotlib Pillow pydicom pynrrd scikit-fmm scikit-image scipy
```

Build both programs and the C library separately. Keep the editable
extension built by pip. The CTest smoke test needs a C99 compiler.

```bash
cmake -S . -B build-native -DCMAKE_BUILD_TYPE=Release -DBUILD_PYTHON=OFF -DBUILD_C_API=ON -DBUILD_TESTING=ON
cmake --build build-native --config Release --parallel
ctest --test-dir build-native -C Release --output-on-failure --no-tests=error
```

After editing C++ sources, headers or `CMakeLists.txt`, repeat the editable
install and the native build. Each binary embeds a [source digest](cmake/source_digest.cmake).
The [test setup](tests/conftest.py) imports this checkout, rebuilds a missing or
stale extension, and rejects mismatched CLI programs and C libraries.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/persistence.cpp` | Top-level dispatch across computation paths and `top_dim` duality |
| `src/ph_2d.cpp` | 1D stack contraction and 2D union-find sweeps, with tiling for large images |
| `src/critical_pairs.cpp`, `src/lazy_column.h` | 3D/4D parallel critical-cell engine and lock-free F₂/Fₚ reduction |
| `src/compute_pairs*.cpp`, `src/reduce_columns.h`, `src/joint_pairs.cpp` | Full-complex cohomology reduction (fallback and `critical=False`) |
| `src/representatives.cpp` | Opt-in F₂ representative cycle extraction |
| `src/euler_curve.cpp` | Streaming Euler characteristic curve computation |
| `src/zigzag*.cpp` | Cubical FastZigzag persistence for binary-mask sequences |
| `src/cripser_c.cpp`, `include/cripser.h` | Stable C ABI |
| `src/cubicalripser_pybind.cpp`, `src/zigzag_pybind.cpp` | `nanobind` Python bindings |
| `cripser/` | Python API, I/O, vectorizations, Wasserstein distance, and `cripser.torch` |
| `tests/` | Dual-path correctness, duality, memory, interrupt, CLI, C API, and PyTorch tests |
| `demo/` | Example notebook, CLI adapters, multi-software harness, and benchmark scripts |

## Running tests and coverage

Run pytest twice, first with `CRIPSER_CRITICAL` **unset**, then with
`CRIPSER_CRITICAL=0` to exercise the alternative 3D/4D reduction.
The first run includes tests that compare both algorithms directly.
They skip when the environment overrides the algorithm choice. Use
separate Python processes because the native code caches the setting.
Explicit paths make a missing CLI program or C library a test failure.

For Linux and macOS with a single-configuration generator, use Bash.

```bash
export CRIPSER_CLI_DIR="$PWD/build-native"
export CRIPSER_C_API_LIB="$CRIPSER_CLI_DIR/libcripser.so"
if [ "$(uname)" = Darwin ]; then export CRIPSER_C_API_LIB="$CRIPSER_CLI_DIR/libcripser.dylib"; fi

unset CRIPSER_CRITICAL
python -m pytest -q -rs
CRIPSER_CRITICAL=0 python -m pytest -q -rs
```

For Windows with the Visual Studio generator, use PowerShell.

```powershell
$env:CRIPSER_CLI_DIR = (Resolve-Path .\build-native\Release).Path
$env:CRIPSER_C_API_LIB = Join-Path $env:CRIPSER_CLI_DIR "cripser.dll"
$env:CRIPSER_CRITICAL = $null
python -X utf8 -m pytest -q -rs
$env:CRIPSER_CRITICAL = "0"
python -X utf8 -m pytest -q -rs
$env:CRIPSER_CRITICAL = $null
```

Inspect the skip summary (`-rs`). Some checks need Linux or Apple MPS.
The dataset download test runs only with `CRIPSER_TEST_DOWNLOADS=1`.

To measure combined Python line coverage, keep the native paths above
and use these two runs in Bash.

```bash
unset CRIPSER_CRITICAL
python -m pytest -q -rs --cov=cripser --cov-report=
CRIPSER_CRITICAL=0 python -m pytest -q -rs --cov=cripser --cov-append \
  --cov-report=term-missing --cov-report=xml:coverage-python.xml
```

The [test workflow](.github/workflows/tests.yml) runs both computations on Linux,
macOS and Windows. Linux produces the `coverage-python` artifact and a
separate `coverage-cpp` report. The two `coverage-runs` jobs instrument the
native targets including the Python extension and run the suites in parallel.
Each saves a gcovr JSON trace for `src/` and `include/`, excluding the
third-party header `src/npy.hpp`. The `coverage-cpp` job merges the traces
and counts each source line once across template instantiations. To reproduce
the report, download both JSON files to the repository root and run the
gcovr command from that job.

The Linux ThreadSanitizer check exercises both CLI programs and selected
threaded routines in the Python extension. It compares one and four threads
for representative cycles, Euler curves, Betti numbers, persistence images
and landscapes. Use a separate, clean checkout with GCC for this build so
the instrumented extension stays separate from the regular one.

```bash
cmake -S . -B build-tsan -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_FLAGS=-fsanitize=thread \
  "-DPython_EXECUTABLE=$(python -c 'import sys; print(sys.executable)')"
cmake --build build-tsan --parallel --target cubicalripser tcubicalripser _cripser
cp "$(cat build-tsan/CMakeFiles/_cripser-RelWithDebInfo.path)" cripser/
CRIPSER_CLI_DIR="$PWD/build-tsan" TSAN_OPTIONS=exitcode=66 \
  python -m pytest -q -rs tests/test_data_races.py
OPENBLAS_NUM_THREADS=1 TSAN_OPTIONS=exitcode=66:halt_on_error=1 \
  LD_PRELOAD="$(g++ -print-file-name=libtsan.so)" python tests/check_threaded_python.py
```

## Distribution checks

The [wheel workflow](.github/workflows/build.yml) builds a source archive
and platform wheels. [The smoke test](tests/test_wheel_smoke.py) exercises
both constructions, float32 and float64 inputs, and C and Fortran layouts.
To check an installed wheel or source archive locally, install it in a fresh
virtual environment, then run `python -I tests/test_wheel_smoke.py` from
the checkout. CI also checks installation from the source archive on
Python 3.9 with NumPy 1.x.

The [native workflow](.github/workflows/cli.yml) builds without Python,
runs CTest and checks both constructions after unpacking the archive.
See [native downloads](docs/installation.md#download-a-workflow-build).

## Code conventions

- Keep C++17 code compiling cleanly under GCC, Clang and MSVC.
- Preserve V/T-construction semantics,
  Alexander–Poincaré–Lefschetz duality, C- and Fortran-contiguous array
  handling, and thread-independent output (values, locations, and row order).
- Spawn worker threads through `parallel.h`
  (`parallel_blocks`) and call `check_interrupt` (`interrupt.h`) in long loops.
- Avoid extra allocations, copies and grid passes in hot paths. For
  performance-sensitive changes, compare Release builds before and after
  on the same inputs, with one worker and automatic scheduling. Report
  runtime and peak memory. See the [benchmark guide](demo/benchmarks/README.md).
- Keep optional features such as `representatives=True` zero-cost when disabled.
- Match the surrounding code style and keep changes focused.

## Pull requests and licensing

- Ensure both `pytest` and `CRIPSER_CRITICAL=0 pytest` pass locally, and add
  focused tests covering new behavior or bug fixes.
- Describe any behavioral or performance impact in your pull request.
- Do not commit build directories, compiled extensions, or generated benchmark
  arrays.
- All original contributions are licensed under the **GNU Lesser General Public
  License v3.0 or later** (`LGPL-3.0-or-later`). Include the SPDX header on new
  source files.

  ```text
  SPDX-License-Identifier: LGPL-3.0-or-later
  ```
