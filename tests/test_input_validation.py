# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""Shapes, memory layouts, types and values of the input."""

import re
import tracemalloc
from itertools import product

import numpy as np
import pytest

import cripser
from cripser import compute_ph, datasets
from helpers import BIG


# An axis longer than 2^15 overflowed the 15-bit coordinate packing in Cube:
# (40000, 2, 2) segfaulted, and (34000, 2, 2) silently reported a clamped
# coordinate (33000 came back as 32767) instead of failing.
def test_oversized_axis_is_rejected(compute_ph_raw):
    for shape, options in [((40000, 2, 2), {}), ((34000, 2, 2), {}),
                           ((40000, 3), {"representatives": True})]:
        with pytest.raises(ValueError, match="exceeds the maximum"):
            compute_ph_raw(np.zeros(shape), **options)


# The same sizes must keep working on the planar path, which uses its own
# wider packing: a long 1D time series is a documented use case.
def test_long_axes_of_planar_input(compute_ph_raw):
    for shape in ((200000,), (40000, 3)):
        full = compute_ph_raw(np.random.default_rng(0).random(shape), maxdim=1)
        assert len(full)
        if len(shape) == 2:
            arr = np.random.default_rng(0).random(shape)
            full_arr = compute_ph_raw(arr, maxdim=1)
            top = compute_ph_raw(arr, top_dim=True)
            expected = full_arr[full_arr[:, 0] == 1]
            assert top.shape == expected.shape and top.tobytes() == expected.tobytes()


def test_empty_axis_is_rejected(compute_ph_raw):
    for shape in ((0, 5), (5, 0), (0,), (3, 0, 2)):
        with pytest.raises(ValueError, match="length 0"):
            compute_ph_raw(np.zeros(shape))


# A single voxel has no edges, so the essential H0 birth was never initialised
# and came back as DBL_MAX instead of the voxel's own value.
def test_single_cell_birth_is_the_cell_value():
    for ndim in range(1, 5):
        assert compute_ph(np.full((1,) * ndim, 3.0))[:, :3].tolist() == [[0, 3.0, np.inf]]


# maxdim was narrowed to 8 bits before being bounded by the input's
# dimensions, so maxdim=256 computed H0 alone and a negative maxdim everything.
def test_maxdim_beyond_the_dimensions(compute_ph_raw):
    for shape in ((9, 10), (5, 6, 7)):
        arr = np.random.default_rng(3).random(shape)
        full = compute_ph_raw(arr, maxdim=len(shape) - 1)
        for maxdim in (len(shape), 256, 2**31 - 1):
            np.testing.assert_array_equal(compute_ph_raw(arr, maxdim=maxdim), full)
        with pytest.raises(ValueError, match="maxdim must not be negative"):
            compute_ph_raw(arr, maxdim=-1)


# ---- Memory layouts ----


@pytest.mark.parametrize("filtration", ["V", "T"])
def test_c_and_fortran_order_give_the_same_table(filtration):
    for shape, options in [((40,), {}), ((9, 14), {}), ((6, 7), {"periodic": (True, False)}),
                           ((5, 6, 7), {"embedded": True}), ((5, 4, 6), {"periodic": (True, False, True)}),
                           ((9, 8, 7), {"threshold": 0.5}), ((9, 8, 7), {"top_dim": True}),
                           ((3, 4, 3, 5), {}), ((3, 4, 3, 2), {"periodic": (False, True) * 2})]:
        arr = datasets.uniform_noise(shape, levels=5, seed=5)
        tables = [compute_ph(np.asarray(arr, order=order), filtration=filtration, **options) for order in "CF"]
        assert len(tables[0])
        np.testing.assert_array_equal(*tables)


# nanobind takes an array as C- or Fortran-contiguous whatever the stride of
# an axis of length 1, so the order must not be read from such an axis: a
# one-channel image moved to the front (stride 1 there, C order) was read as
# Fortran order, and a Fortran array with a new first axis (stride 0 there) as
# C order, with permuted or wrong pairs and no error.
def _moved_channel(a):
    # An image with a channel axis of its own (stride 1 element), moved to
    # the front as torch's permute(2, 0, 1) does.
    image = np.empty(a.shape + (1,))
    image[..., 0] = a
    return np.moveaxis(image, -1, 0)


@pytest.mark.parametrize("view", [
    _moved_channel, lambda a: np.asfortranarray(a)[None], lambda a: np.expand_dims(np.asfortranarray(a), 0),
    lambda a: np.asfortranarray(a)[:, None], lambda a: a[..., None],
], ids=["moved channel", "Fortran, new axis", "Fortran, expand_dims", "Fortran, inner axis", "C, last axis"])
def test_views_with_an_axis_of_length_one(compute_ph_raw, view):
    for shape in ((5, 6), (6, 6), (4, 3, 5)):
        arr = view(datasets.uniform_noise(shape, seed=8))
        assert arr.flags.c_contiguous or arr.flags.f_contiguous
        copy = np.array(arr, order="C", copy=True)
        np.testing.assert_array_equal(compute_ph_raw(arr), compute_ph_raw(copy))
    arr = view(np.zeros((4, 3, 5)))
    index = tuple(min(i, n - 1) for i, n in zip((0, 2, 1, 3), arr.shape))
    arr[index] = np.nan
    with pytest.raises(ValueError, match=re.escape(f"input value at index {index} is NaN")):
        compute_ph_raw(arr, maxdim=0)


# ---- Types ----


# Float32 is widened while it is copied into the grid.
@pytest.mark.parametrize("filtration", ["V", "T"])
def test_float32_gives_the_table_of_float64(filtration):
    for shape, options in [((21,), {}), ((17, 11), {"periodic": (False, True), "coeff": 3}),
                           ((7, 9), {"threshold": np.nextafter(1., 2.)}), ((4, 1, 3), {"embedded": True}),
                           ((5, 6, 7), {"representatives": True}), ((4, 5, 3), {"top_dim": True, "embedded": True}),
                           ((3, 4, 2, 5), {"periodic": True, "top_dim": True}),
                           ((4, 3, 5, 4), {"coeff": 3, "critical": False})]:
        for order in "CF":
            a = np.array(np.random.default_rng(3).integers(-4, 6, shape), dtype=np.float32, order=order)
            a.flat[:4] = [0.1, -0., 0., np.nextafter(np.float32(1), np.float32(2))]
            a.setflags(write=False)
            expected, actual = (compute_ph(x, filtration=filtration, **options) for x in (a.astype(np.float64), a))
            if "representatives" in options:
                assert actual[1] == expected[1]
                expected, actual = expected[0], actual[0]
            assert actual.dtype == np.float64 and actual.shape == expected.shape
            assert actual.tobytes() == expected.tobytes()


def test_integers_and_booleans_give_the_table_of_float64(compute_ph_raw):
    rng = np.random.default_rng(0)
    shapes = ((30,), (6, 7), (5, 4, 6), (3, 4, 2, 3))
    for dtype, shape, order in product("?BbHhIiq", shapes, "CF"):
        full = (0, 1) if dtype == "?" else (np.iinfo(dtype).min, np.iinfo(dtype).max)
        if dtype == "q":
            full = (-2**53, 2**53)
        for least, greatest in (full, (0, 1) if full[0] == 0 else (-2, 2)):
            a = np.array(rng.integers(least, greatest, shape, endpoint=True), dtype=dtype, order=order)
            a.flat[:2] = least, greatest
            for options in ({}, {"embedded": True}, {"threshold": 0.5}, {"top_dim": len(shape) > 1}):
                actual, expected = (compute_ph_raw(x, **options) for x in (a, a.astype(np.float64)))
                assert actual.shape == expected.shape and actual.tobytes() == expected.tobytes(), (
                    dtype, shape, order, least, options)


def test_input_is_read_without_a_copy():
    for dtype, order, filtration in product("dfBhHi?", "CF", "VT"):
        a = np.ones((60, 50, 40), dtype=dtype, order=order)
        if dtype == "?":
            a = a.transpose(1, 0, 2)  # contiguous in neither order
        tracemalloc.start()  # NumPy reports its arrays to it
        try:
            compute_ph(a, filtration=filtration)
            # Booleans take one copy, of one byte per value.
            assert tracemalloc.get_traced_memory()[1] < (2 if dtype == "?" else 1) * a.size, (dtype, order)
        finally:
            tracemalloc.stop()


def test_strided_byte_swapped_and_unaligned_input(compute_ph_raw):
    for dtype in (np.float32, np.float64, np.int16):
        a = np.arange(35, dtype=dtype).reshape(7, 5)
        unaligned = np.ndarray(a.shape, dtype, buffer=bytearray(a.nbytes + 1), offset=1)
        unaligned[...] = a
        for view in (a[::-1, ::2], a.astype(a.dtype.newbyteorder()), unaligned):
            np.testing.assert_array_equal(compute_ph(view), compute_ph(view.astype(np.float64)))
        with pytest.raises(ValueError, match="aligned"):  # only compute_ph makes a copy
            compute_ph_raw(unaligned)


def test_counting_sort_matches_radix_sort(compute_ph_raw):
    rng = np.random.default_rng(0)
    for (shape, levels), least in product((((4, 5), 8), ((40, 50), 3000)), (0, -5, -40000, 70000)):
        grid = rng.integers(least, least + levels, shape)
        counted = compute_ph_raw(grid)
        # Integral values take the counting sort.  A shift by a half forces the
        # radix sort, with the same ties and locations.
        shifted = compute_ph_raw(grid + 0.5)
        shifted[:, 1:3] -= np.where(shifted[:, 1:3] < BIG, 0.5, 0)
        np.testing.assert_array_equal(counted, shifted, err_msg=f"{shape} {least}")
    # The radix sort puts -0.0 before 0.0, also beside negative integers.  One
    # pixel, too large to be in a pair, forces it.
    grid = rng.choice([-2, -1, -0.0, 0.0, 1, 2], (40, 50))
    tables = []
    for grid[0, 0] in (9, 9.5):
        tables.append(compute_ph_raw(grid))
    np.testing.assert_array_equal(*tables)
    # Without negative integers, the two zeros are tied.
    grid = np.where(grid == 0, grid, np.abs(np.round(grid)))
    np.testing.assert_array_equal(compute_ph_raw(grid), compute_ph_raw(grid + 0.0))


# ---- NaN ----


# A NaN value has no place in the filtration.  It used to give wrong pairs on
# every path (intervals ending before they begin, classes missing), and the
# 3D/4D reduction could run without end while its memory grew.  H_0 alone is
# computed by union-find, which ends even with NaN, so these tests cannot run
# away if the check is lost.
def test_nan_is_rejected(compute_ph_raw):
    for options in ({}, {"embedded": True}, {"top_dim": True}, {"periodic": True}, {"representatives": True},
                    {"threshold": 0.5}):
        # Either sign (NaN from 0/0 has its sign bit set) at either end of the copy.
        for shape, order, sign, where in [((7,), "C", 1, -1), ((5, 6), "F", -1, 0), ((4, 5, 3), "C", -1, 0),
                                          ((4, 5, 3), "F", 1, -1), ((3, 4, 2, 3), "F", -1, -1)]:
            arr = np.asarray(np.random.default_rng(3).random(shape), order=order)
            arr.flat[where] = np.copysign(np.nan, sign)
            index = tuple(int(i) for i in np.unravel_index(where % arr.size, shape))
            with pytest.raises(ValueError, match=re.escape(f"input value at index {index} is NaN")):
                compute_ph_raw(arr, maxdim=0, **options)


def test_nan_is_rejected_by_the_python_functions():
    arr = np.zeros((3, 4, 5))
    arr[1, 2, 3] = np.nan
    message = re.escape("input value at index (1, 2, 3) is NaN")
    for filtration in ("V", "T"):
        with pytest.raises(ValueError, match=message):
            compute_ph(arr, filtration=filtration, maxdim=0)
    torch = pytest.importorskip("torch")
    with pytest.raises(ValueError, match=message):
        cripser.compute_ph_torch(torch.tensor(arr), maxdim=0)
