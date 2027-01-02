# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""Cycle representatives (representatives=True)."""

import gc
import itertools

import numpy as np
import pytest

import cripser


# The type of a cell by the axes it spans, bit a for axis a.
TYPES = {3: {0: 0, 1: 0, 2: 1, 4: 2, 3: 0, 5: 1, 6: 2, 7: 0},
         4: {0: 0, 1: 0, 2: 1, 4: 2, 8: 3, 3: 0, 5: 1, 6: 2, 9: 3, 10: 4, 12: 5,
             7: 0, 11: 1, 13: 2, 14: 3, 15: 0}}


def _reference_cycles(arr, filtration, periodic, threshold, maxdim):
    """The classes and cycles from reducing the whole boundary matrix, with
    the cells ordered by birth, dimension, type and coordinates."""
    ndim, slots = arr.ndim, max(3, arr.ndim)
    shape = arr.shape + (1,) * (slots - ndim)
    wraps = tuple(periodic) + (False,) * (slots - ndim)
    dual = filtration == "T"  # the voxels are the top cells
    length = [n + (dual and a < ndim and not wraps[a]) for a, n in enumerate(shape)]
    births = {}
    for axes in range(1 << slots):
        spanned = [a for a in range(slots) if axes >> a & 1]
        if any(a >= ndim for a in spanned):
            continue
        for at in np.ndindex(*(n - (a in spanned and not wraps[a]) for a, n in enumerate(length))):
            free = [a for a in range(ndim) if (axes >> a & 1) != dual]
            values = []
            for steps in itertools.product((0, 1), repeat=len(free)):
                voxel = list(at)
                for a, step in zip(free, steps):
                    voxel[a] += -step if dual else step
                    if wraps[a]:
                        voxel[a] %= shape[a]
                if all(0 <= v < n for v, n in zip(voxel, shape)):
                    values.append(arr[tuple(voxel[:ndim])])
            birth = min(values) if dual else max(values)
            if birth < threshold:
                births[axes, at] = birth

    def key(cell):
        axes, at = cell
        return births[cell], bin(axes).count("1"), TYPES[slots][axes], at[::-1]

    order = sorted(births, key=key)
    number = {cell: i for i, cell in enumerate(order)}
    owner, classes, creators = {}, [], {}
    for i, (axes, at) in enumerate(order):
        column, chain = set(), {i}
        for a in range(slots):
            if axes >> a & 1:
                far = list(at)
                far[a] = (at[a] + 1) % length[a] if wraps[a] else at[a] + 1
                column ^= {number[axes ^ 1 << a, at]}
                column ^= {number[axes ^ 1 << a, tuple(far)]}
        while column and max(column) in owner:
            other, chain_of_other = owner[max(column)]
            column = column ^ other
            chain = chain ^ chain_of_other
        if column:
            owner[max(column)] = column, chain
            classes.append((creators.pop(max(column)), births[axes, at]))
        else:
            creators[i] = chain
    classes += [(chain, threshold) for chain in creators.values()]
    found = []
    for chain, death in classes:
        axes, at = order[max(chain)]
        dim, birth = bin(axes).count("1"), births[axes, at]
        if dim <= maxdim and birth != death:
            found.append((dim, birth, death, [[*at, TYPES[slots][axes]] for axes, at in
                                              (order[i] for i in sorted(chain))]))
    return found


# One pixel wide, an image has the cycles of the 1D input on its own axis.
@pytest.mark.parametrize("filtration", ["V", "T"])
@pytest.mark.parametrize("shape", [(17,), (1, 9), (9, 1), (5, 6), (2, 3), (4, 3, 5), (2, 3, 2), (2, 2, 24),
                                   (3, 2, 3, 3)], ids=lambda shape: "x".join(map(str, shape)))
def test_representatives_are_those_of_the_full_reduction(filtration, shape, monkeypatch):
    if len(shape) == 4 and filtration == "V":
        monkeypatch.setenv("CRIPSER_4D_SPLIT", "1")
    rng = np.random.default_rng(sum(shape))
    d = len(shape)
    settings = {tuple(p and n > 1 for p, n in zip(periodic, shape)) for periodic in
                [(False,) * d, (True,) * d, (True,) + (False,) * (d - 1), (False,) + (True,) * (d - 1)]}
    for levels in (None, 3):
        for infinite in (False, True):
            arr = rng.random(shape) if levels is None else rng.integers(levels, size=shape).astype(float)
            if infinite:  # otherwise every cell enters, and a torus has its top class
                arr[tuple(rng.integers(n) for n in shape)] = np.inf
            for periodic in settings:
                for threshold in (np.inf, 0.7 * arr[arr < np.inf].max()):
                    table, cycles = cripser.compute_ph(arr, filtration=filtration, periodic=periodic,
                                                       threshold=threshold, representatives=True, maxdim=d)
                    assert len(cycles) == len(table)
                    got = [(*row[:3], cycle) for row, cycle in zip(table.tolist(), cycles)]
                    assert sorted(got) == sorted(_reference_cycles(arr, filtration, periodic, threshold, d))
                    table_a, cycles_a = cripser.compute_ph(arr, filtration=filtration, periodic=periodic,
                                                           threshold=threshold, representatives="array", maxdim=d)
                    assert table_a.shape == table.shape and table_a.tobytes() == table.tobytes()
                    assert [c.tolist() for c in cycles_a] == cycles


# The table is computed first, and its rows are found again by their values:
# ties of -0.0 and 0.0, which can come from different voxels, and a threshold
# at one of them used to fail here, and so did 1D input.
def test_the_table_is_that_without_representatives(compute_ph_raw):
    rng = np.random.default_rng(5)
    for shape, order in [((2, 2), "C"), ((13, 30), "F"), ((31,), "C"), ((5, 6, 4), "C"), ((3, 4, 3, 2), "F")]:
        for arr in (np.zeros(shape), np.asarray(rng.choice([-1.0, -0.0, 0.0, 1.0], shape), order=order)):
            for periodic in (False, True, (False, True) * 2):
                for embedded in (False, True):
                    for threshold in (np.inf, 0.0, -0.0, 0.5, -np.inf):
                        options = dict(maxdim=4, embedded=embedded, threshold=threshold,
                                       periodic=periodic if isinstance(periodic, bool) else periodic[:len(shape)])
                        expected = compute_ph_raw(arr, representatives=False, **options)
                        table, cycles = compute_ph_raw(arr, representatives=True, **options)
                        table_a, cycles_a = compute_ph_raw(arr, representatives="array", **options)
                        assert table.shape == expected.shape and table.tobytes() == expected.tobytes()
                        assert table_a.shape == expected.shape and table_a.tobytes() == expected.tobytes()
                        assert len(cycles) == len(table)
                        assert [c.tolist() for c in cycles_a] == cycles


def test_representatives_do_not_depend_on_threads(compute_ph_raw):
    rng = np.random.default_rng(6)
    cases = [
        (rng.choice([-1.0, -0.0, 0.0, 0.5, 1.0], (260, 260)), 0.75),
        (rng.integers(0, 4, (42, 42, 42)).astype(np.float64), np.inf),
        (rng.integers(0, 4, (12, 12, 12, 12)).astype(np.float64), np.inf),
    ]
    for arr, threshold in cases:
        for periodic in (False, True):
            table, cycles = compute_ph_raw(
                arr, representatives=True, periodic=periodic, threshold=threshold, n_threads=1
            )
            table_a1, cycles_a1 = compute_ph_raw(
                arr, representatives="array", periodic=periodic, threshold=threshold, n_threads=1
            )
            assert len(cycles) > 768  # enough for three threads
            assert table_a1.tobytes() == table.tobytes()
            assert [c.tolist() for c in cycles_a1] == cycles
            for n_threads in (0, 3):
                got = compute_ph_raw(
                    arr, representatives=True, periodic=periodic, threshold=threshold, n_threads=n_threads
                )
                assert got[0].shape == table.shape and got[0].tobytes() == table.tobytes()
                assert got[1] == cycles
                got_a = compute_ph_raw(
                    arr, representatives="array", periodic=periodic, threshold=threshold, n_threads=n_threads
                )
                assert got_a[0].shape == table_a1.shape and got_a[0].tobytes() == table_a1.tobytes()
                assert len(got_a[1]) == len(cycles_a1)
                for ca, cb in zip(got_a[1], cycles_a1):
                    np.testing.assert_array_equal(ca, cb)


def test_signed_zero_exact_first_fifo_and_power_of_two_integer_endpoints():
    # Exact bitwise (-0.0 vs +0.0) endpoint matching must take precedence over
    # cross-sign fallback so cycle order matches the class order.
    arr = np.array([-1.0, -1.0, 0.0, -1.0, -0.0, -1.0, 1.0], dtype=np.float64)
    pairs, cycles = cripser.computePH(arr, representatives=True)
    pairs_a, cycles_a = cripser.computePH(arr, representatives="array")
    assert pairs.tobytes() == pairs_a.tobytes()
    assert [c[0][0] for c in cycles] == [5, 3, 0]
    assert [int(c[0, 0]) for c in cycles_a] == [5, 3, 0]

    # Power-of-two count of distinct integer endpoints exercises hash avalanche.
    n = 128
    grid = np.full((2 * n, 2 * n), 2e6, dtype=np.float64)
    grid[::2, ::2] = np.arange(n * n, dtype=np.float64).reshape(n, n)
    p_grid, c_grid = cripser.computePH(grid, maxdim=0, representatives="array", n_threads=1)
    assert len(p_grid) == n * n and len(c_grid) == n * n


def test_top_dim_is_rejected():
    for mode in (True, "array"):
        with pytest.raises(ValueError, match="top_dim"):
            cripser.computePH(np.eye(7), maxdim=1, top_dim=True, representatives=mode)


def test_array_representatives_layout_lifetime_and_validation():
    for shape, width in (((18, 19), 4), ((5, 6, 5), 4), ((4, 3, 4, 3), 5)):
        arr = np.random.default_rng(17).random(shape)
        pairs, cycles = cripser.compute_ph(arr, representatives="array", maxdim=len(shape))
        _, list_cycles = cripser.compute_ph(arr, representatives=True, maxdim=len(shape))
        assert len(cycles) == len(pairs) > 0
        assert [c.tolist() for c in cycles] == list_cycles
        base = cycles[0].base
        assert isinstance(base, np.ndarray) and base.dtype == np.int32 and base.shape[1] == width
        cursor = 0
        for c in cycles:
            assert isinstance(c, np.ndarray) and c.dtype == np.int32
            assert c.ndim == 2 and c.shape[1] == width
            assert c.flags.c_contiguous and c.flags.writeable
            assert c.base is base
            assert c.ctypes.data == base.ctypes.data + cursor * width * 4
            cursor += len(c)
        assert cursor == len(base)
        # Disjoint writability and survival after deleting parent outputs.
        saved = cycles[-1]
        expected_copy = saved.copy()
        cycles[0][0, 0] += 100
        np.testing.assert_array_equal(saved, expected_copy)
        del pairs, cycles, base
        gc.collect()
        np.testing.assert_array_equal(saved, expected_copy)

    # Empty output (0 rows) in both modes.
    for mode in (True, "array"):
        empty_p, empty_c = cripser.compute_ph(np.ones(32760), threshold=0.0, representatives=mode)
        assert len(empty_p) == 0 and empty_c == []

    # Invalid mode arguments rejected across all entry points.
    for fn in (cripser.compute_ph, cripser.computePH, cripser.computePH_T):
        for bad_str in ("", "list", "arrays", "true", "false"):
            with pytest.raises(ValueError, match="representatives"):
                fn(np.eye(4), representatives=bad_str)
        for bad_type in (0, 1, None, np.bool_(True), []):
            with pytest.raises(TypeError):
                fn(np.eye(4), representatives=bad_type)


def test_garbage_collector_is_left_as_it_was():
    before = gc.isenabled()
    try:
        for enabled in (True, False):
            gc.enable() if enabled else gc.disable()
            cripser.compute_ph(np.eye(5), representatives=True)
            assert gc.isenabled() == enabled
    finally:
        gc.enable() if before else gc.disable()
