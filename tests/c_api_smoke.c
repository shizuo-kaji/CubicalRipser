/* SPDX-License-Identifier: LGPL-3.0-or-later
 * This file is part of CubicalRipser.
 * See LICENSE and COPYING in the project root for full license terms.
 */
#include <cripser.h>
#include <math.h>
#include <stdio.h>

/* Keep checks active in Release builds. */
#define CHECK(test) do { \
    if (!(test)) { \
        fprintf(stderr, "line %d: %s failed (%s)\n", __LINE__, #test, result.error); \
        cripser_free_result(&result); \
        return 1; \
    } \
} while (0)

int main(void) {
    const double image[] = {0, 1, 1, 0};
    const float image_f32[] = {0.1f, 1, 1, 0.2f};
    const size_t shape[] = {2, 2};
    cripser_result result = {0};
    cripser_options options = CRIPSER_OPTIONS_INIT;

    CHECK(cripser_abi_version() == CRIPSER_ABI_VERSION);
    cripser_options_init(NULL);

    /* Diagonal minima merge at 1 in V, and already touch at 0 in T. */
    CHECK(cripser_compute_ph(image, 4, shape, 2, NULL, &result) == 0);
    CHECK(result.rows == 2 && result.columns == 9 && result.data);
    CHECK(result.data[0] == 0 && result.data[1] == 0 && result.data[2] == 1);
    CHECK(isinf(result.data[11]) && result.data[11] > 0);
    cripser_free_result(&result);
    CHECK(!result.data && !result.rows && !result.columns);

    options.flags = CRIPSER_T_CONSTRUCTION | CRIPSER_RAW_DEATHS;
    CHECK(cripser_compute_ph(image, 4, shape, 2, &options, &result) == 0);
    CHECK(result.rows == 1 && result.columns == 9 && result.data);
    CHECK(result.data[2] == DBL_MAX);
    cripser_free_result(&result);

    options.abi_version++;
    CHECK(cripser_compute_ph(image, 4, shape, 2, &options, &result) == CRIPSER_ABI_MISMATCH);
    CHECK(result.error[0] && !result.data);
    cripser_options_init(&options);
    CHECK(options.abi_version == CRIPSER_ABI_VERSION && options.flags == 0);
    options.flags = CRIPSER_NO_LOCATIONS | CRIPSER_RAW_DEATHS;
    CHECK(cripser_compute_ph(image, 4, shape, 2, &options, &result) == CRIPSER_OK);
    CHECK(result.rows == 2 && result.columns == 3 && result.data && !result.error[0]);
    CHECK(result.data[2] == 1 && result.data[5] == DBL_MAX);
    cripser_free_result(&result);

    CHECK(cripser_compute_ph_f32(image_f32, 4, shape, 2, &options, &result) == CRIPSER_OK);
    CHECK(result.rows == 2 && result.columns == 3 && result.data);
    CHECK(result.data[1] == (double)image_f32[3] && result.data[2] == 1);
    CHECK(result.data[4] == (double)image_f32[0] && result.data[5] == DBL_MAX);
    cripser_free_result(&result);

    options.threshold = 0;
    CHECK(cripser_compute_ph(image, 4, shape, 2, &options, &result) == CRIPSER_OK);
    CHECK(!result.rows && result.columns == 3 && !result.data);
    cripser_free_result(&result);

    CHECK(cripser_compute_ph(image, 3, shape, 2, &options, &result) == CRIPSER_INVALID_ARGUMENT);
    CHECK(result.error[0] && !result.data);
    cripser_free_result(&result);
    cripser_free_result(&result);
    cripser_free_result(NULL);
    return 0;
}
