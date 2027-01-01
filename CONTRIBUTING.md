# Contributing to CubicalRipser

Thank you for your interest in contributing to CubicalRipser. This guide covers
building from source, running the test and coverage suites, repository layout,
and conventions for pull requests.

## Development setup

CubicalRipser consists of a C++17 core (`src/`), a C interface
(`include/cripser.h`), a `nanobind` Python extension, and a pure-Python API
(`cripser/`).

Install Python dependencies and build the editable extension:

```bash
python -m pip install "setuptools>=77.0.3" wheel "cmake>=3.26" "nanobind>=2.0" numpy pytest pytest-cov
python -m pip install -e . --no-build-isolation
```

To build the command-line programs and the C shared library in an out-of-tree
Release directory:

```bash
cmake -S . -B /path/to/cripser-build -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_C_API=ON -DBUILD_TESTING=OFF
cmake --build /path/to/cripser-build --config Release --parallel
```

Note that built binaries embed a source digest of `src/`, `include/`, and
`CMakeLists.txt` (`cmake/source_digest.cmake`). After editing any file in those
paths, rebuild the extension and native targets before importing `cripser` or
running tests.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/persistence.cpp` | Top-level dispatch across computation paths and `top_dim` duality |
| `src/ph_2d.cpp` | 1D/2D planar engine with radix/counting sort and tile-parallel union-find |
| `src/critical_pairs.cpp`, `src/lazy_column.h` | 3D/4D parallel critical-cell engine and lock-free F₂/Fₚ reduction |
| `src/compute_pairs*.cpp`, `src/reduce_columns.h`, `src/joint_pairs.cpp` | Full-complex cohomology reduction (fallback and `critical=False`) |
| `src/representatives.cpp` | Opt-in F₂ representative cycle extraction |
| `src/euler_curve.cpp` | Streaming Euler characteristic curve computation |
| `src/zigzag*.cpp` | Cubical FastZigzag persistence for binary-mask sequences |
| `src/cripser_c.cpp`, `include/cripser.h` | Stable C ABI |
| `src/cubicalripser_pybind.cpp` | `nanobind` Python bindings |
| `cripser/` | Python API, I/O, vectorizations, Wasserstein distance, and `cripser.torch` |
| `tests/` | Dual-path correctness, duality, memory, interrupt, CLI, C API, and PyTorch tests |
| `demo/` | Example notebook, CLI adapters, multi-software harness, and benchmark scripts |

## Running tests and coverage

Run the full test suite on both the default critical-cell path and the
full-complex reduction path:

```bash
export CRIPSER_CLI_DIR=/path/to/cripser-build
export CRIPSER_C_API_LIB=/path/to/cripser-build/libcripser.so

python -m pytest -q -rs
CRIPSER_CRITICAL=0 python -m pytest -q -rs
```

(On Windows, point `CRIPSER_CLI_DIR` to `<build>/Release` and
`CRIPSER_C_API_LIB` to `<build>/Release/cripser.dll`.)

Measure Python line coverage for `cripser/`:

```bash
python -m pytest --cov=cripser --cov-report=term-missing
```

On Linux, check thread safety of the CLI programs under ThreadSanitizer:

```bash
cmake -S . -B /path/to/cripser-tsan -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DBUILD_TESTING=OFF -DBUILD_PYTHON=OFF -DCMAKE_CXX_FLAGS=-fsanitize=thread
cmake --build /path/to/cripser-tsan --parallel --target cubicalripser tcubicalripser
CRIPSER_CLI_DIR=/path/to/cripser-tsan TSAN_OPTIONS=exitcode=66 \
  python -m pytest -q -rs tests/test_data_races.py
```

## Code conventions

- **C++17 portability**: keep code compiling cleanly under GCC, Clang, and MSVC.
- **Correctness and determinism**: preserve V/T-construction semantics,
  Alexander--Poincaré--Lefschetz duality, C- and Fortran-contiguous array
  handling, and thread-independent output (values, locations, and row order).
- **Concurrency and cancellation**: spawn worker threads through `parallel.h`
  (`parallel_blocks`) and call `check_interrupt` (`interrupt.h`) in long loops.
- **Performance**: avoid unnecessary heap allocations, extra copies, or passes
  over large grids in hot paths. When changing performance-sensitive code,
  benchmark a Release build before and after.
- **Opt-in features**: keep features such as `representatives=True` zero-cost
  when disabled.
- **Style**: match surrounding code style in the file you edit; keep changes
  focused and avoid unrelated refactoring.

## Pull requests and licensing

- Ensure both `pytest` and `CRIPSER_CRITICAL=0 pytest` pass locally, and add
  focused tests covering new behavior or bug fixes.
- Describe any behavioral or performance impact in your pull request.
- Do not commit build directories, compiled extensions, or generated benchmark
  arrays.
- All original contributions are licensed under the **GNU Lesser General Public
  License v3.0 or later** (`LGPL-3.0-or-later`). Include the SPDX header on new
  source files:

  ```text
  SPDX-License-Identifier: LGPL-3.0-or-later
  ```
