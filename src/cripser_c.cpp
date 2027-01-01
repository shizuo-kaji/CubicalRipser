/* SPDX-License-Identifier: LGPL-3.0-or-later
 * This file is part of CubicalRipser.
 * See LICENSE and COPYING in the project root for full license terms.
 */
#include "cripser.h"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>

#include "build_info.h"
#include "dense_cubical_grids.h"
#include "persistence.h"

namespace {

int fail(cripser_result *out, int status, const char *message) {
    std::snprintf(out->error, sizeof(out->error), "%s", message);
    return status;
}

template <typename Input>
Persistence compute(const Input *values, size_t count, const size_t *shape,
                    size_t ndim, const cripser_options &opts) {
    constexpr uint32_t flags = CRIPSER_FORTRAN_ORDER | CRIPSER_T_CONSTRUCTION |
        CRIPSER_EMBEDDED | CRIPSER_TOP_DIM | CRIPSER_NO_CRITICAL | CRIPSER_RAW_DEATHS |
        CRIPSER_NO_LOCATIONS;
    if (opts.flags & ~flags)
        throw std::invalid_argument("unknown flags");
    if (!values || !shape)
        throw std::invalid_argument("values and shape must not be null");
    if (ndim < 1 || ndim > 4)
        throw std::invalid_argument("ndim must be between 1 and 4");
    if (opts.periodic >> ndim)
        throw std::invalid_argument("periodic mask refers to a missing axis");
    if (opts.n_threads < 0)
        throw std::invalid_argument("n_threads must not be negative");

    // Validate the buffer before the top-dimension path can scan it.
    uint32_t axes[4] = {1, 1, 1, 1};
    size_t elements = 1;
    for (size_t i = 0; i < ndim; ++i) {
        if (!shape[i])
            throw std::invalid_argument("invalid axis length in shape");
        if (shape[i] > UINT32_MAX - 4u)
            throw std::length_error("axis too large for the padded grid");
        if (elements > SIZE_MAX / sizeof(double) / shape[i])
            throw std::length_error("input size overflows size_t");
        elements *= shape[i];
        axes[i] = static_cast<uint32_t>(shape[i]);
    }
    Config config;
    config.maxdim = opts.maxdim;
    config.modulus = checked_modulus(opts.coeff);
    config.threshold = checked_threshold(opts.threshold);
    config.num_threads = opts.n_threads;
    config.periodic = static_cast<uint8_t>(opts.periodic);
    config.tconstruction = (opts.flags & CRIPSER_T_CONSTRUCTION) != 0;
    config.embedded = (opts.flags & CRIPSER_EMBEDDED) != 0;
    config.critical_cells = (opts.flags & CRIPSER_NO_CRITICAL) == 0;
    if (opts.flags & CRIPSER_TOP_DIM) config.method = ALEXANDER;
    // Give C callers a range status for packed cell coordinates. Long
    // time series and ordinary planar images use their own wider encoding.
    const bool packed = ndim >= 3 || (ndim == 1 && config.periodic) ||
        (ndim == 2 && config.method == ALEXANDER && axes[0] > 1 && axes[1] > 1);
    if (packed && *std::max_element(axes, axes + ndim) > CUBE_MAX_AXIS)
        throw std::length_error("axis exceeds the maximum packed cell coordinate");
    DenseCubicalGrids grid(config, static_cast<uint8_t>(ndim),
                           axes[0], axes[1], axes[2], axes[3]);
    if (elements != count)
        throw std::invalid_argument("count must equal the product of shape");
    return compute_persistence(grid, values, (opts.flags & CRIPSER_FORTRAN_ORDER) != 0, config);
}

} // namespace

extern "C" uint32_t cripser_abi_version(void) {
    return CRIPSER_ABI_VERSION;
}

extern "C" void cripser_options_init(cripser_options *options) {
    if (options) *options = CRIPSER_OPTIONS_INIT;
}

template <typename Input>
static int compute_ph(const Input *values, size_t count, const size_t *shape, size_t ndim,
                      const cripser_options *options, cripser_result *out) {
    if (!out) return CRIPSER_INVALID_ARGUMENT;
    *out = {};
    if (options && options->abi_version != CRIPSER_ABI_VERSION)
        return fail(out, CRIPSER_ABI_MISMATCH, "unsupported cripser_options ABI version");
    try {
        const cripser_options defaults = CRIPSER_OPTIONS_INIT;
        const auto &opts = options ? *options : defaults;
        const auto ph = compute(values, count, shape, ndim, opts);
        const size_t axes = ndim == 4 ? 4 : 3;
        const size_t columns = (opts.flags & CRIPSER_NO_LOCATIONS) ? 3 : 3 + 2 * axes;
        const size_t rows = ph.pairs.size();
        if (rows > SIZE_MAX / sizeof(double) / columns)
            throw std::length_error("output size overflows size_t");

        // The grid has been released. Write the same rows as compute_ph
        // directly into the caller's result, preserving the order of ties.
        std::unique_ptr<double[]> data(rows ? new double[rows * columns] : nullptr);
        const bool normalize = (opts.flags & CRIPSER_RAW_DEATHS) == 0;
        for (size_t i = 0; i < rows; ++i) {
            const auto &p = ph.pairs[i];
            double *row = data.get() + i * columns;
            row[0] = p.dim;
            row[1] = p.birth;
            row[2] = normalize && p.death >= DBL_MAX / 2
                ? std::numeric_limits<double>::infinity() : p.death;
            if (columns == 3) continue;
            const auto b = ph.input_voxel(p.birth_x, p.birth_y, p.birth_z, p.birth_w);
            const auto d = ph.input_voxel(p.death_x, p.death_y, p.death_z, p.death_w);
            for (size_t a = 0; a < axes; ++a) {
                row[3 + a] = static_cast<double>(b[a]);
                row[3 + axes + a] = static_cast<double>(d[a]);
            }
        }
        out->data = data.release();
        out->rows = rows;
        out->columns = columns;
        return CRIPSER_OK;
    } catch (const std::invalid_argument &e) {
        return fail(out, CRIPSER_INVALID_ARGUMENT, e.what());
    } catch (const std::length_error &e) {
        return fail(out, CRIPSER_RANGE_ERROR, e.what());
    } catch (const std::bad_alloc &e) {
        return fail(out, CRIPSER_ALLOCATION_ERROR, e.what());
    } catch (const std::exception &e) {
        return fail(out, CRIPSER_INTERNAL_ERROR, e.what());
    } catch (...) {
        return fail(out, CRIPSER_INTERNAL_ERROR, "unknown CubicalRipser error");
    }
}

extern "C" int cripser_compute_ph(const double *values, size_t count,
                                  const size_t *shape, size_t ndim,
                                  const cripser_options *options, cripser_result *out) {
    return compute_ph(values, count, shape, ndim, options, out);
}

extern "C" int cripser_compute_ph_f32(const float *values, size_t count,
                                      const size_t *shape, size_t ndim,
                                      const cripser_options *options, cripser_result *out) {
    return compute_ph(values, count, shape, ndim, options, out);
}

extern "C" void cripser_free_result(cripser_result *result) {
    if (!result) return;
    delete[] result->data;
    *result = {};
}
