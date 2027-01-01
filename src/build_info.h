/* SPDX-License-Identifier: LGPL-3.0-or-later
 * This file is part of CubicalRipser.
 * See LICENSE and COPYING in the project root for full license terms.
 */
/* The digest of the sources a binary was built from (cmake/source_digest.cmake),
 * kept in the binary even where nothing refers to it.  The Python package and
 * the tests refuse a binary built from other sources than those beside it
 * (cripser/_build_check.py).  Include this in one source file per binary. */
#pragma once

#if __has_include("source_digest.h")
#include "source_digest.h"
#else
#define CRIPSER_SOURCE_DIGEST "unknown" // built without CMake (src/Makefile)
#endif

#if defined(_MSC_VER)
#if defined(_M_IX86) // 32-bit Windows puts an underscore before C names
#pragma comment(linker, "/include:_cripser_source_digest")
#else
#pragma comment(linker, "/include:cripser_source_digest")
#endif
extern "C" extern const char cripser_source_digest[] = CRIPSER_SOURCE_DIGEST;
#else
extern "C" __attribute__((visibility("hidden"))) const char cripser_source_digest[];
__attribute__((used)) const char cripser_source_digest[] = CRIPSER_SOURCE_DIGEST;
#endif
