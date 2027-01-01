# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""Coefficients in F_p (``coeff``).

Over F_p, H_1 of 3D input and H_1, H_2 of 4D input can differ from F_2: a
loop that is q times a generator dies when that generator enters over F_p
exactly when p divides q.  On the 3-torus the top dimension can differ too.
Everything else is the same for every p.
"""

import numpy as np
import pytest

import cripser
from helpers import intervals


def _noise(shape, seed):
    return np.random.default_rng(seed).random(shape)


def _six_connected(points):
    """The voxel path through the points, one axis step at a time."""
    path = [tuple(points[0])]
    for target in points[1:]:
        cur = list(path[-1])
        for a in range(len(cur)):
            while cur[a] != target[a]:
                cur[a] += 1 if target[a] > cur[a] else -1
                path.append(tuple(cur))
    return path


def _cable(q, n=32, radius=9.0, tube=4.0):
    """A closed curve (value 0) winding q times along a solid torus (value 1),
    in a cube of value 2.  In the solid torus the curve is q times the
    generator, so over F_p its H_1 class dies at 1, where the generator is
    born, exactly when p divides q; otherwise it lives until 2."""
    t = np.linspace(0.0, 2 * np.pi, 8000, endpoint=False)
    c = n / 2
    ring = radius + tube * np.cos(t)
    points = np.rint(np.stack(
        [ring * np.cos(q * t) + c, ring * np.sin(q * t) + c, tube * np.sin(t) + c], axis=1,
    )).astype(int)
    arr = np.full((n, n, n), 2.0)
    g = np.indices(arr.shape) - c
    arr[np.hypot(np.hypot(g[0], g[1]) - radius, g[2]) <= tube + 2] = 1.0
    for v in _six_connected(np.vstack([points, points[:1]])):
        arr[v] = 0.0
    return arr


def _double_winding_tube(n=16):
    """On the 3-torus, value 1 on a closed curve that winds twice around axis
    0 (and once around a circle across it), 0 elsewhere.  Over F_2 the
    complement of the curve has three classes in H_2, which the torus has, and
    a class in H_1 that dies at 1; over F_3 one of the three H_2 classes is
    born at 1 instead."""
    t = np.linspace(0.0, 1.0, 4000, endpoint=False)
    points = np.rint(np.stack(
        [2 * n * t, n / 2 + n / 4 * np.cos(2 * np.pi * t), n / 2 + n / 4 * np.sin(2 * np.pi * t)],
        axis=1,
    )).astype(int)
    arr = np.zeros((n, n, n))
    for x, y, z in _six_connected(np.vstack([points, points[:1] + [2 * n, 0, 0]])):
        arr[x % n, y, z] = 1.0
    return arr


@pytest.mark.parametrize("filtration", ["V", "T"])
def test_cable_splits_when_p_divides_the_winding(filtration):
    for q in (2, 3):
        cable = _cable(q)
        for arr in (cable, np.repeat(cable[..., None], 2, axis=3)):  # the same complex times an interval
            for p in (2, 3, 5):
                ph = cripser.compute_ph(arr, filtration=filtration, coeff=p)
                expected = [(1, 0, 1), (1, 1, 2)] if q % p == 0 else [(1, 0, 2)]
                assert intervals(ph) == [(0, 0, np.inf)] + expected


# (input, constructions, periodic, dimensions whose intervals over F_2 differ
# from those over F_3).  The random ones were found with GUDHI.  In the last,
# the 3-torus example is taken times a periodic axis of length 2: by the
# Kunneth formula, its H_1 and H_2 appear again one dimension up.
CASES = {
    "3D": (lambda: _noise((20, 20, 20), 22), "T", False, {1}),
    "3D, V": (lambda: _noise((24, 24, 24), 8), "V", False, {1}),
    "4D": (lambda: _noise((12, 12, 12, 12), 11), "T", False, {1, 2}),
    "small 4D": (lambda: _noise((8, 8, 8, 8), 0), "VT", False, set()),
    "3-torus": (_double_winding_tube, "VT", True, {1, 2}),
    "4-torus": (lambda: np.repeat(_double_winding_tube()[..., None], 2, axis=3), "VT", True, {1, 2, 3}),
}


@pytest.mark.parametrize("name, filtration", [(name, f) for name in CASES for f in CASES[name][1]])
def test_fields(name, filtration):
    arr, _, periodic, differ = CASES[name]
    arr = arr()
    d = arr.ndim
    options = dict(filtration=filtration, periodic=periodic)
    tables = {p: cripser.compute_ph(arr, maxdim=d, coeff=p, **options) for p in (2, 3, 5)}
    for k in range(d + 1):
        f2, f3 = (tables[p][tables[p][:, 0] == k] for p in (2, 3))
        if k in differ:
            assert intervals(f2) != intervals(f3)
        else:  # with the same locations and order
            np.testing.assert_array_equal(f2, f3)
    for p in (2, 3):
        top = cripser.compute_ph(arr, top_dim=True, coeff=p, **options)
        assert intervals(top) == intervals(tables[p], d - 1)

    gd = pytest.importorskip("gudhi")
    for p, table in tables.items():
        cells = {"vertices" if filtration == "V" else "top_dimensional_cells": arr}
        cc = gd.PeriodicCubicalComplex(**cells, periodic_dimensions=[periodic] * d)
        pairs = cc.persistence(homology_coeff_field=p, min_persistence=0)
        assert intervals(table) == sorted((dim, *pair) for dim, pair in pairs)


def test_1d_and_2d_do_not_depend_on_p(compute_ph_raw):
    for shape in ((60,), (24, 24)):
        arr = _noise(shape, 1)
        for options in ({}, {"periodic": True}, {"top_dim": True}, {"periodic": True, "top_dim": True}):
            np.testing.assert_array_equal(compute_ph_raw(arr, coeff=7, **options), compute_ph_raw(arr, **options))


def test_large_prime():
    arr = _noise((24, 24, 24), 8)
    small, large = (cripser.compute_ph(arr, coeff=p) for p in (46337, 2**31 - 1))
    np.testing.assert_array_equal(large, small)


def test_rejected_coefficients():
    arr = np.zeros((3, 3, 3))
    for coeff in (0, 1, 4, 9, -3, 2**31):
        with pytest.raises(ValueError, match="prime below 2\\^31"):
            cripser.compute_ph(arr, coeff=coeff)
    with pytest.raises(ValueError, match="coeff=2"):
        cripser.compute_ph(arr, coeff=3, representatives=True)


@pytest.mark.parametrize("filtration", ["V", "T"])
def test_cli(run_cli, run_cli_process, filtration):
    arr = _noise((20, 20, 20), 22)
    expected = (cripser.computePH if filtration == "V" else cripser.computePH_T)(arr, coeff=3)
    # In the reduction of every cell, columns that are not cached are added as
    # their coboundaries alone.
    for options in ([], ["--no-critical", "--min_recursion_to_cache", "1000000"],
                    ["--no-critical", "--cache_size", "3"]):
        np.testing.assert_array_equal(run_cli(arr, filtration, "--coeff", "3", *options), expected)
    result = run_cli_process(arr, filtration, "--coeff", "4")
    assert result.returncode == 1 and "prime below 2^31" in result.stderr
