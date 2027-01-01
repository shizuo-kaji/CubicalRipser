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


def _elder_rule_1d_oracle(arr: np.ndarray, filtration: str, threshold: float) -> np.ndarray:
    """Brute-force 1D H0 elder-rule reference matching V/T and signed-zero sort order."""
    p = np.asarray(arr, dtype=np.float64)
    n = p.size
    tcon = filtration == "T"
    vh = n + 1 if tcon else n
    ne = n if tcon else max(n - 1, 0)

    def vbirth(v: int) -> float:
        if not tcon:
            return float(p[v])
        m = threshold
        if v > 0 and p[v - 1] < m:
            m = float(p[v - 1])
        if v < n and p[v] < m:
            m = float(p[v])
        return m

    def vpix(v: int, b: float) -> int:
        if not tcon:
            return v
        if v < n and p[v] == b:
            return v
        if v > 0 and p[v - 1] == b:
            return v - 1
        return 0 if v == 0 else v - 1

    def ebirth(e: int) -> float:
        if tcon:
            return float(p[e])
        # Match C++ std::max(a, b) which returns a when !(a < b), preserving signed zero.
        return float(p[e + 1]) if p[e] < p[e + 1] else float(p[e])

    def epix(e: int) -> int:
        if tcon:
            return e
        return e if p[e] >= p[e + 1] else e + 1

    edges = [(e, ebirth(e)) for e in range(ne) if ebirth(e) < threshold]
    small_int = all(
        dt >= 0.0 and dt <= 65535.0 and float(int(dt)) == dt for _, dt in edges
    )

    def ekey(dt: float) -> int:
        u = int(np.float64(dt).view(np.uint64))
        if small_int and u == (1 << 63):
            u = 0
        return (u ^ 0xFFFFFFFFFFFFFFFF) if (u >> 63) else (u | (1 << 63))

    edges.sort(key=lambda it: (ekey(it[1]), it[0]))
    parent = list(range(vh))
    vb = [vbirth(v) for v in range(vh)]

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    finite_rows = []
    for e, dt in edges:
        ru, rv = find(e), find(e + 1)
        if ru == rv:
            continue
        if vb[ru] < vb[rv] or (vb[ru] == vb[rv] and ru < rv):
            older, younger = ru, rv
        else:
            older, younger = rv, ru
        parent[younger] = older
        if vb[younger] != dt:
            finite_rows.append(
                [0.0, vb[younger], dt, float(vpix(younger, vb[younger])), 0.0, 0.0,
                 float(epix(e)), 0.0, 0.0]
            )
    ess_death = np.inf if threshold >= np.finfo(np.float64).max / 2.0 else threshold
    ess_rows = [
        [0.0, vb[v], ess_death, float(vpix(v, vb[v])), 0.0, 0.0, -1.0, -1.0, -1.0]
        for v in range(vh)
        if parent[v] == v and vb[v] < threshold
    ]
    rows = finite_rows + ess_rows
    return np.asarray(rows, dtype=np.float64) if rows else np.empty((0, 9), dtype=np.float64)


def test_1d_parallel_chunks_with_ties_signed_zeros_and_oscillation(compute_ph_raw):
    rng = np.random.default_rng(17)
    for arr in (
        np.array([-1.0, +0.0, -0.0, -1.0]),
        np.array([+0.0, -1.0, +0.0, -0.0, -1.0, 65536.0]),
        np.array([-0.0, +0.0, -0.0, +0.0, 255.0]),
        rng.choice([-2.0, -0.0, 0.0, 1.0, 3.0], size=45),
    ):
        for filt in ("V", "T"):
            for thr in (None, 1.0, 0.0):
                kw = {} if thr is None else {"threshold": thr}
                ref_thr = np.finfo(np.float64).max if thr is None else thr
                want = _elder_rule_1d_oracle(arr, filt, ref_thr)
                got = cripser.compute_ph(arr, filtration=filt, n_threads=1, **kw)
                assert got.shape == want.shape and got.tobytes() == want.tobytes(), (filt, thr)

    n = 600001
    ties = rng.choice([-2.0, -0.0, 0.0, 1.0, 3.0, np.inf], size=n)
    t = np.arange(n, dtype=np.float64)
    damped = np.where((t.astype(np.int64) & 1) == 0, 1.0 - t / n, -1.0 + t / n)
    growing = damped[::-1].copy()
    for arr in (ties, damped, growing):
        for kwargs in ({}, {"threshold": 1.0}, {"embedded": True}):
            expected = compute_ph_raw(arr, n_threads=1, **kwargs)
            for nt in (2, 4, 0):
                got = compute_ph_raw(arr, n_threads=nt, **kwargs)
                assert got.shape == expected.shape and got.tobytes() == expected.tobytes(), (nt, kwargs)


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
