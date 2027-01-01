/* SPDX-License-Identifier: LGPL-3.0-or-later
 * This file is part of CubicalRipser.
 * See LICENSE and COPYING in the project root for full license terms.
 */
/* CubicalRipser C API. See docs/c-api.md for the column and option definitions. */
#ifndef CRIPSER_H
#define CRIPSER_H

#include <float.h>
#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#  if defined(CRIPSER_C_EXPORTS)
#    define CRIPSER_API __declspec(dllexport)
#  else
#    define CRIPSER_API __declspec(dllimport)
#  endif
#elif defined(__GNUC__)
#  define CRIPSER_API __attribute__((visibility("default")))
#else
#  define CRIPSER_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

enum {
    CRIPSER_FORTRAN_ORDER  = 1u << 0, /* first axis varies fastest */
    CRIPSER_T_CONSTRUCTION = 1u << 1,
    CRIPSER_EMBEDDED       = 1u << 2,
    CRIPSER_TOP_DIM        = 1u << 3,
    CRIPSER_NO_CRITICAL    = 1u << 4,
    CRIPSER_RAW_DEATHS     = 1u << 5, /* keep DBL_MAX instead of +infinity */
    CRIPSER_NO_LOCATIONS   = 1u << 6  /* return only dimension, birth, death */
};

/* Stable return codes. Both compute functions return int regardless of enum size. */
enum {
    CRIPSER_OK               = 0,
    CRIPSER_INVALID_ARGUMENT = 1,
    CRIPSER_ABI_MISMATCH     = 2,
    CRIPSER_RANGE_ERROR      = 3,
    CRIPSER_ALLOCATION_ERROR = 4,
    CRIPSER_INTERNAL_ERROR   = 5
};

/* Both public struct layouts are fixed for ABI version 1. */
typedef struct {
    uint32_t abi_version;
    int32_t maxdim;
    double threshold;
    int32_t coeff;
    int32_t n_threads; /* 0 selects automatic scheduling, negative is invalid */
    uint32_t periodic;  /* bit i identifies the ends of axis i */
    uint32_t flags;     /* bitwise OR of the flags above */
} cripser_options;

#define CRIPSER_ABI_VERSION 1
#define CRIPSER_OPTIONS_INIT { CRIPSER_ABI_VERSION, 3, DBL_MAX, 2, 0, 0, 0 }

typedef struct {
    double *data;      /* row-major [dim, birth, death, creator..., destroyer...] */
    size_t rows;
    size_t columns;    /* 9 for 1D-3D, 11 for 4D, 3 with CRIPSER_NO_LOCATIONS */
    char error[256];   /* NUL-terminated, empty on success */
} cripser_result;

/* Check the loaded ABI before passing a struct. Initialize options to
 * CRIPSER_OPTIONS_INIT, or do nothing for a NULL options pointer. */
CRIPSER_API uint32_t cripser_abi_version(void);
CRIPSER_API void cripser_options_init(cripser_options *options);

/* Input is a contiguous buffer of count doubles, with ndim (1-4) axis lengths.
 * The library borrows the input until the call returns. NULL options select
 * CRIPSER_OPTIONS_INIT (C order, V-construction). The return value is CRIPSER_OK on
 * success. On failure a non-NULL out contains the diagnostic and no data.
 * out is output-only. Free a previous result before reusing the same struct. */
CRIPSER_API int cripser_compute_ph(const double *values, size_t count,
                                   const size_t *shape, size_t ndim,
                                   const cripser_options *options, cripser_result *out);

/* Same contract with count contiguous float values. The grid, threshold
 * and returned table use double precision. */
CRIPSER_API int cripser_compute_ph_f32(const float *values, size_t count,
                                      const size_t *shape, size_t ndim,
                                      const cripser_options *options, cripser_result *out);

/* Release data with the same library that allocated it, then clear the struct.
 * Safe for NULL, a zero-initialized result, or a result from a failed call. */
CRIPSER_API void cripser_free_result(cripser_result *result);

#ifdef __cplusplus
}
#endif
#endif
