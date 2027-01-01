# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""The threaded phases and the released GIL must not change any result."""

from concurrent.futures import ThreadPoolExecutor
import re

import numpy as np
import pytest

import cripser


# 1D and 2D input is split among workers from 2 * 2^16 pixels on: these take up
# to four.  test_critical_cells.py has the threads of 3D and 4D input.  The 3D
# and 4D shapes with top_dim are large enough that four workers, on a machine
# of four cores or more, compute the dual from its critical cells
# (persistence.cpp), and one sorts all of its edges.  With maxdim=0 comes the
# copy into the grid, in tiles from Fortran order.
@pytest.mark.parametrize("shapes, options", [
    ([(300000,), (300000, 1), (1, 300000), (512, 512)], [{}, {"embedded": True}]),
    ([(512, 512)], [{"periodic": True}, {"periodic": (True, False), "embedded": True},
                    {"periodic": (False, True), "embedded": True},
                    {"top_dim": True}, {"top_dim": True, "embedded": True},
                    {"top_dim": True, "periodic": True}]),
    ([(52, 51, 54), (3, 210, 215), (19, 20, 18, 21)],
     [{"top_dim": True, **more} for more in ({}, {"embedded": True}, {"threshold": 0.95}, {"periodic": True})]),
    ([(70, 31, 66), (2, 300, 200), (300, 200, 2), (18, 17, 20, 19)],
     [{"maxdim": 0, **more} for more in ({}, {"embedded": True}, {"periodic": True})]),
    ([(66, 64, 65), (16, 17, 32, 33)], [{"critical": False, "maxdim": 0}]),
], ids=["1D and 2D", "2D, periodic", "top_dim", "copy", "every edge"])
def test_output_does_not_depend_on_threads(compute_ph_raw, shapes, options):
    rng = np.random.default_rng(0)
    for shape in shapes:
        signed = rng.integers(-1500, 80, size=shape, dtype=np.int16)
        signed[tuple(slice(n // 2) for n in shape)] -= 1500  # not the same range for every worker
        for arr in (rng.random(shape), (rng.integers(20, size=shape) / 20).astype(np.float32), signed):
            for kwargs in options:
                expected = compute_ph_raw(arr, n_threads=1, **kwargs)
                assert len(expected)
                for n_threads, order in ((0, "C"), (4, "F"), (3, "C"), (1, "F")):
                    np.testing.assert_array_equal(
                        compute_ph_raw(np.asarray(arr, order=order), n_threads=n_threads, **kwargs), expected)


# Large enough for the 2D sweeps in tiles (tiled_sweeps_pay in ph_2d.cpp), on a
# machine of four cores or more, and with enough values for them.
def test_2d_sweeps_in_tiles(compute_ph_raw):
    arr = np.random.default_rng(0).integers(100, size=(1450, 1440), dtype=np.int16)
    for kwargs in ({}, {"maxdim": 0}, {"top_dim": True}, {"top_dim": True, "periodic": True},
                   {"threshold": 97}, {"embedded": True}, {"periodic": True, "maxdim": 2},
                   {"periodic": (True, False)}, {"periodic": (False, True)},
                   {"inf_cutoff": True}):
        expected = compute_ph_raw(arr, n_threads=1, **kwargs)
        got = compute_ph_raw(arr, n_threads=4, **kwargs)
        assert got.shape == expected.shape and got.tobytes() == expected.tobytes(), str(kwargs)


def test_subnormal_numbers_are_the_same_to_every_worker(compute_ph_raw):
    torch = pytest.importorskip("torch")
    for shape in ((400, 400), (70, 70, 70)):
        arr = np.ones(shape, dtype=np.float32)
        arr[tuple(n - 10 for n in shape)] = 1e-40  # zero, once subnormal numbers are flushed
        if not torch.set_flush_denormal(True):
            pytest.skip("this processor does not flush subnormal numbers")
        try:
            tables = [compute_ph_raw(arr, maxdim=0, threshold=1e-41, n_threads=n) for n in (1, 4)]
        finally:
            torch.set_flush_denormal(False)
        assert len(tables[0]) == 1
        np.testing.assert_array_equal(*tables)


def test_concurrent_calls_match_sequential():
    """The GIL is released during the computation, so calls really do overlap."""
    rng = np.random.default_rng(2)
    images = [rng.random((48, 48, 48)) for _ in range(4)]
    expected = [cripser.compute_ph(a, maxdim=2) for a in images]
    with ThreadPoolExecutor(4) as pool:
        got = list(pool.map(lambda a: cripser.compute_ph(a, maxdim=2), images))
    for want, have in zip(expected, got):
        assert np.array_equal(want, have)


# In the dual, each vertex of a line along the last axis is in an apparent pair
# with the edge to the next, and every second one has a critical edge.
def test_top_dim_with_a_long_chain_of_apparent_pairs(compute_ph_raw):
    z = np.arange(20000)
    arr = np.full((3, 3, z.size), -2e5)
    arr[0, 0] = 2.0 * z
    arr[0, 1:] = np.where(z % 2 == 0, -1e5, -1e5 - 2)
    expected = compute_ph_raw(arr, top_dim=True, periodic=True, n_threads=1)
    assert np.isinf(expected[:, 2]).sum() + (expected[:, 2] > 1e300).sum() >= 3
    np.testing.assert_array_equal(
        compute_ph_raw(arr, top_dim=True, periodic=True, n_threads=4), expected)


def test_nan_is_found_by_any_worker(compute_ph_raw):
    for order in "CF":
        for shape, where in (((70, 31, 66), (69, 30, 65)), ((70, 31, 66), (40, 0, 1)), ((400, 390), (300, 2))):
            for embedded in (False, True):
                arr = np.zeros(shape, order=order)
                arr[where] = np.nan
                with pytest.raises(ValueError, match=re.escape(f"input value at index {where} is NaN")):
                    compute_ph_raw(arr, maxdim=0, embedded=embedded)
        # With two NaNs, the reported index is the first in input memory order.
        arr = np.zeros((400, 390), order=order)
        arr[0, 1] = arr[1, 0] = np.nan
        first = "(0, 1)" if order == "C" else "(1, 0)"
        with pytest.raises(ValueError, match=re.escape(f"input value at index {first} is NaN")):
            compute_ph_raw(arr, maxdim=0, embedded=True)
