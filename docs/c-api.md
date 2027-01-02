# C API

[Manual](README.md) · [Installation](installation.md) · [Public header](../include/cripser.h)

The shared library computes ordinary persistence of one 1D–4D array per call.
It uses the same C++ implementation as the CLI and Python. The C interface
has no Python runtime dependency. For representative cycles or zigzag
persistence, use the [Python API](python-api.md).

## Build and test

From a source checkout with CMake 3.26+, a C++17 compiler and a C compiler
for the smoke test, run

```bash
cmake -S . -B build-native -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_LIBDIR=lib -DBUILD_PYTHON=OFF -DBUILD_C_API=ON -DBUILD_TESTING=ON
cmake --build build-native --config Release --parallel
ctest --test-dir build-native -C Release --output-on-failure --no-tests=error
cmake --install build-native --config Release --prefix "$PWD/package"
```

These commands work in Bash or PowerShell. In a Visual Studio developer
command prompt, replace `"$PWD/package"` with `"%CD%\package"`.
Alternatively, unpack a [native archive](installation.md#download-a-workflow-build)
into `package/`. Use the header and library from the same build. The Python
wheels do not contain this library.

## Example

Save this file as `example.c`. Two diagonal minima give one finite H₀
interval in V and none in T. Both constructions have one essential interval.

```c
#include <cripser.h>
#include <stdio.h>

int main(void) {
    const double image[] = {0, 1, 1, 0};
    const size_t shape[] = {2, 2};
    if (cripser_abi_version() != CRIPSER_ABI_VERSION) return 1;
    cripser_options options;
    cripser_options_init(&options);
    cripser_result result = {0};
    options.maxdim = 0;
    options.flags = CRIPSER_NO_LOCATIONS;
    /* For T, add options.flags |= CRIPSER_T_CONSTRUCTION here. */
    if (cripser_compute_ph(image, 4, shape, 2, &options, &result) != CRIPSER_OK) {
        fprintf(stderr, "%s\n", result.error);
        return 1;
    }
    for (size_t i = 0; i < result.rows; ++i) {
        const double *row = result.data + i * result.columns;
        printf("%g,%g,%g\n", row[0], row[1], row[2]);
    }
    cripser_free_result(&result);
    return 0;
}
```

On Linux and macOS, compile and run with

```bash
cc -std=c99 example.c -Ipackage/include -Lpackage/lib -lcripser \
  -Wl,-rpath,"$PWD/package/lib" -o example
./example
```

On Windows, use a Visual Studio x64 developer command prompt.

```bat
cl /std:c11 /Ipackage\include example.c package\lib\cripser.lib
set "PATH=%CD%\package\bin;%PATH%"
.\example.exe
```

The V example prints the following two rows. Enabling
`CRIPSER_T_CONSTRUCTION` leaves only the second row.

```text
0,0,1
0,0,inf
```

## Input and options

Choose the function by the input buffer's native element type.

| Function | Input pointer | Output elements |
| --- | --- | --- |
| `cripser_compute_ph` | `const double *` (float64) | `double` |
| `cripser_compute_ph_f32` | `const float *` (float32) | `double` |

Both accept the same remaining arguments. The float32 entry point converts
values to double while filling the grid, avoiding a separate float64 input
copy. The threshold and all returned values retain double precision.

Pass a contiguous, aligned buffer in native byte order and an array of
`size_t` axis lengths in the original axis order. Set `count` to the number
of elements, equal to the product of the axis lengths. Keep both buffers
valid and unchanged for the entire call. Strided views must be packed
first. In C order the last axis varies fastest. In Fortran order the first
varies fastest. Keep the same shape and set `CRIPSER_FORTRAN_ORDER` for
Fortran data.

Pass `NULL` for default options. To customize them, use
`cripser_options options = CRIPSER_OPTIONS_INIT;` or call
`cripser_options_init(&options)`. Both set the ABI version to 1. Keep that
version when changing fields. Calling `cripser_options_init(NULL)` is safe.

| Field | Default | Meaning |
| --- | --- | --- |
| `maxdim` | 3 | Highest degree to compute. Must be nonnegative. Use 4 for H₄ on the four-torus. |
| `threshold` | `DBL_MAX` | Only cells with filtration value strictly below this cutoff enter. Positive infinity selects the default. |
| `coeff` | 2 | Prime modulus below 2³¹. |
| `n_threads` | 0 | Zero selects automatic scheduling. Positive values request a worker count. Negative values are invalid. See [threading](python-api.md#parallelism). |
| `periodic` | 0 | Bit `1u << i` identifies the two ends of axis `i`, starting at zero. Each selected axis must exist and have length at least two. |
| `flags` | 0 | Combine the flags below with bitwise OR. |

| Flag | Effect |
| --- | --- |
| `CRIPSER_FORTRAN_ORDER` | Read the first axis fastest. |
| `CRIPSER_T_CONSTRUCTION` | Treat values as top cells (default V uses vertices). |
| `CRIPSER_EMBEDDED` | Negate input values and apply the [embedding convention](concepts.md#alexander-duality-and-embedding). |
| `CRIPSER_TOP_DIM` | Keep only degree `ndim - 1` even on a torus. This overrides `maxdim` and uses the [dual shortcut](concepts.md#top-dimensional-shortcut) when applicable. |
| `CRIPSER_NO_CRITICAL` | Select reduction of every cell in 3D/4D. The environment variable `CRIPSER_CRITICAL` takes precedence. |
| `CRIPSER_RAW_DEATHS` | Keep raw deaths, including `DBL_MAX`. By default deaths at or above `DBL_MAX / 2` become positive infinity, as in Python. |
| `CRIPSER_NO_LOCATIONS` | Return only dimension, birth and death. This skips conversion of grid coordinates and reduces the output to three doubles per pair. Can be combined with `CRIPSER_RAW_DEATHS`. |

For example, set `options.periodic = 1u << 1;` for a cylinder with axis 1
periodic. The bit refers to the same input axis in both memory orders.
With `n_threads = 1`, the two planar sweeps can still run concurrently.

The [input shape limits](python-api.md#input-shape-and-memory-layout) apply.
All axes must be nonempty. Input values and the threshold must be free of
NaNs. See [missing values](concepts.md#missing-values) for masking.
The C API also checks that the input and padded grid byte counts fit in `size_t`.
In 4D the sum of the padded grid strides in elements must fit in a signed
32-bit stencil offset. When `CRIPSER_TOP_DIM` can use the dual grid, these
checks allow for the larger of the original and dual padding. This can
reject a borderline shape even if the actual values would select the
smaller grid. The checks do not scan the input.

## Output and lifetime

On success the function returns `CRIPSER_OK`. Read `result.data` as a row-major
matrix, even for Fortran input. The first three columns give dimension,
birth and death. Unless `CRIPSER_NO_LOCATIONS` is set, the creator coordinates
and then the destroyer coordinates follow. Each uses three columns for
1D–3D or four for 4D. Coordinates are zero-based in input axis order.
At a finite cutoff, surviving classes have that cutoff as their raw death
and `-1` in every destroyer coordinate. The same coordinates mark an
essential class in a complete filtration. See [output semantics](concepts.md)
for padding, missing locations and ties. An empty diagram has zero rows,
the usual column count and a null data pointer.

Each concurrent call needs a separate output struct. The caller owns the returned
buffer and must call `cripser_free_result(&result)` through the allocating
library before reusing the struct or unloading the library. In a wrapper,
keep the owner alive until all array views have been released. Do not call
`free()` on the buffer or free a second copy of the struct.
`cripser_free_result` clears the struct and is safe for a null pointer, a
zero-initialized result, or a failed call.

## Status and ABI compatibility

Both computation functions return an `int`. On failure, a non-null output struct
contains a NUL-terminated diagnostic in `error` and no allocated data.
Use the status code for program logic. Diagnostic wording can change.

| Code | Value | Meaning |
| --- | --- | --- |
| `CRIPSER_OK` | 0 | Success, including an empty diagram |
| `CRIPSER_INVALID_ARGUMENT` | 1 | Required pointer is null, or shape, count, value or option is invalid |
| `CRIPSER_ABI_MISMATCH` | 2 | Unsupported options ABI version |
| `CRIPSER_RANGE_ERROR` | 3 | Size, coordinate or indexing limit exceeded |
| `CRIPSER_ALLOCATION_ERROR` | 4 | Memory allocation failed |
| `CRIPSER_INTERNAL_ERROR` | 5 | Unexpected computation error |

Before passing any structs, wrappers should check that
`cripser_abi_version()` returns the ABI version they support. Version 1
fixes the layouts of both `cripser_options` and `cripser_result` for the
target platform, including field order, field types and the 256-byte error
buffer. Use native alignment and the platform's `size_t` width. New functions
or flag bits can be added without repurposing existing flags or status codes.
An incompatible layout requires a new ABI version and separate entry points.

The [C smoke test](../tests/c_api_smoke.c) runs under CTest. To compare
the complete rows, including locations and row order, against Python,
use the [development setup](../CONTRIBUTING.md#development-setup) from
the same checkout. Set `CRIPSER_C_API_LIB` to the full path of the shared
library and run `python -m pytest -q -rs tests/test_c_api.py`. With the
installation above, choose `package/lib/libcripser.so` on Linux,
`package/lib/libcripser.dylib` on macOS or `package/bin/cripser.dll` on Windows.
The explicit path prevents a missing library from silently skipping the tests.
