# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""The computation from critical cells (the default, --critical, critical=True)
must give what the reduction of every cell (--no-critical, critical=False)
gives, on any thread count."""

import os

import numpy as np
import pytest

import cripser
from cripser import datasets
from helpers import periodic_axes


MARKER = "ends of the critical edges"  # printed with --verbose by the computation from critical cells
REFERENCE = "--no-critical"  # the reduction of every cell


# Each test compares the two computations itself.  CRIPSER_CRITICAL would
# override the choice: the extension reads it once per process, so the Python
# functions would take one computation for both runs, and every CLI run would
# take it too.  Run without it (the default run of the suite).
pytestmark = pytest.mark.skipif(
    "CRIPSER_CRITICAL" in os.environ,
    reason="compares the two computations itself; run without CRIPSER_CRITICAL")


def checkerboard4d():
    x, y, z, w = np.indices((18, 18, 18, 18))
    return (2 * ((z + w) % 2) + (w % 2)).astype(np.float64)


# The integer volumes have many equal values, so the tie rules matter.  With
# three workers the scan and the reduction of the larger ones run on several
# threads.  The homology of the two of test_coeff.py depends on the field.
VOLUMES = {
    "noise": lambda: datasets.uniform_noise((40, 36, 33), seed=3),
    "levels": lambda: datasets.uniform_noise((34, 36, 35), levels=4, seed=4),
    "smooth": lambda: datasets.gaussian_random_field((40, 40, 40), sigma=2.0, seed=5),
    "smooth_levels": lambda: np.round(
        2 * datasets.gaussian_random_field((36, 40, 38), sigma=3.0, seed=6)),
    "fortran": lambda: np.asfortranarray(datasets.uniform_noise((35, 33, 37), seed=7)),
    "noise4d": lambda: datasets.uniform_noise((16, 15, 14, 13), seed=8),
    "levels4d": lambda: datasets.uniform_noise((13, 14, 16, 15), levels=3, seed=9),
    "thin": lambda: datasets.uniform_noise((1, 60, 70), seed=10),
    # More than 2^16 critical cells of one dimension: their list is sorted on
    # several threads.
    "long_lists": lambda: datasets.uniform_noise((48, 50, 52), seed=14),
    "small": lambda: datasets.uniform_noise((10, 11, 12), levels=4, seed=16),
    "small4d": lambda: datasets.uniform_noise((6, 5, 6, 5), levels=4, seed=19),
    "smooth4d": lambda: datasets.gaussian_random_field((18, 17, 16, 15), sigma=2.2, seed=18),
    "checkerboard4d": checkerboard4d,
    "field": lambda: np.random.default_rng(22).random((20, 20, 20)),
    "field4d": lambda: np.random.default_rng(11).random((12, 12, 12, 12)),
}

# The stored columns keep their coefficients in 1, 2 or 4 bytes as p needs:
# 257 and 65537 are the smallest primes that need 2 and 4.
FIELDS = [{"coeff": p} for p in (3, 257, 65537, 2**31 - 1)]
OPTIONS = {
    "levels": [{}, {"maxdim": 0}, {"embedded": True}, {"threshold": 1.0}, {"top_dim": True}, *FIELDS],
    "levels4d": [{}, {"maxdim": 1}, {"maxdim": 2}, {"embedded": True}, {"threshold": 1.0}, *FIELDS],
    "smooth": [{}, {"maxdim": 1}, {"embedded": True}, {"threshold": 1.0}],
    "small": [{}, {"representatives": True}, {"representatives": True, "periodic": True}],
    "small4d": [{"representatives": True}, {"representatives": True, "periodic": True}],
    "smooth4d": [{}, {"periodic": True, "maxdim": 4}],
    "checkerboard4d": [{"maxdim": 1}],
    "field": FIELDS,
    "field4d": FIELDS,
}


def _compare(arr, n_threads=(1, 3, 0), **options):
    """The default on some thread counts against the reduction of every cell."""
    options["inf_cutoff"] = False  # keep deaths at DBL_MAX
    expected = cripser.compute_ph(arr, critical=False, **options)
    for n in n_threads:
        got = cripser.compute_ph(arr, n_threads=n, **options)
        table, reference = got, expected
        if options.get("representatives"):
            assert got[1] == expected[1]
            table, reference = got[0], expected[0]
        # Byte for byte, so that the sign of a zero counts too.
        np.testing.assert_array_equal(table, reference, err_msg=f"{options}, n_threads={n}")
        assert table.tobytes() == reference.tobytes()
    return reference


@pytest.mark.parametrize("filtration", ["V", "T"])
@pytest.mark.parametrize("name", sorted(VOLUMES))
def test_critical_matches_default(filtration, name):
    arr = VOLUMES[name]()
    for options in OPTIONS.get(name, [{}]):
        assert len(_compare(arr, filtration=filtration, **options))


def test_critical_vertex_directions_on_large_grids():
    # At 2^20 vertices these grids store one direction byte per vertex.
    # Critical edges require decoding the directions into union-find parents.
    noise = datasets.uniform_noise((128, 128, 64), levels=8, seed=107)
    assert len(_compare(noise, (4,), filtration="V", maxdim=2)) > 1

    # Repeated wells keep the 4D reduction of every cell inexpensive.
    axes = np.ogrid[:32, :32, :32, :32]
    wells = sum((axis % 16 - 8) ** 2 for axis in axes) // 8
    assert len(_compare(wells.astype(np.float64), (4,), filtration="V", maxdim=3)) > 1


# Every set of periodic axes, also of length 2, where two cells have the same
# faces.  On the larger inputs several threads scan and reduce.
@pytest.mark.parametrize("filtration", ["V", "T"])
@pytest.mark.parametrize("shape", [(34, 33, 37), (4, 2, 5), (14, 13, 14, 13), (2, 4, 3, 2)],
                         ids=lambda shape: "x".join(map(str, shape)))
def test_critical_matches_default_with_periodic_axes(filtration, shape):
    axes = list(periodic_axes(shape))[1:]
    settings = [(None, periodic) for periodic in axes] + [(4, periodic) for periodic in axes]
    if np.prod(shape) > 1000:  # the last axis, all others, all
        settings = [(None, axes[0]), (4, axes[-2]), (4, axes[-1])]
    for levels, periodic in settings:
        arr = datasets.uniform_noise(shape, levels=levels, seed=17)
        _compare(arr, (1, 3), filtration=filtration, periodic=periodic)
        _compare(arr, (0,), filtration=filtration, periodic=periodic, coeff=3, maxdim=2,
                 threshold=0.6 * arr.max())


@pytest.mark.parametrize("filtration", ["V", "T"])
def test_critical_on_small_input(filtration, monkeypatch):
    for force_split in (None, "1"):
        if force_split is None:
            monkeypatch.delenv("CRIPSER_4D_SPLIT", raising=False)
        else:
            monkeypatch.setenv("CRIPSER_4D_SPLIT", force_split)
        for arr, options in [
            (np.zeros((1, 1, 1)), {}),
            (np.zeros((5, 4, 3)), {}),
            (np.zeros((3, 3, 2, 2)), {}),
            (np.ones((4, 4, 4)), {"threshold": 1.0}),  # no cell enters
            (np.arange(24.0).reshape(1, 1, 24) % 5, {}),
            (np.arange(160.0).reshape(1, 1, 2, 80) % 7, {"maxdim": 0}),
            ((np.indices((13, 15, 15)).sum(axis=0) % 3 == 2).astype(np.float64), {"threshold": 1.0}),
            (np.arange(64.0).reshape(4, 4, 4) % 3, {"embedded": True}),
            (np.zeros((2, 3, 2)), {"periodic": True}),
            (np.zeros((2, 2, 2, 2)), {"periodic": True}),
            (np.where(datasets.uniform_noise((5, 5, 5, 5), levels=3, seed=21) == 0,
                      -0.0,
                      datasets.uniform_noise((5, 5, 5, 5), levels=3, seed=22) - 1.0),
             {"periodic": True, "coeff": 3, "maxdim": 4}),
        ]:
            _compare(arr, (1, 0), filtration=filtration, **options)


# The budget is read once per process, so this runs the CLI.
@pytest.mark.parametrize("filtration", ["V", "T"])
@pytest.mark.parametrize("name, coeff", [("smooth", "2"), ("levels4d", "2"), ("field", "3"), ("field4d", "3"),
                                         ("field4d", "257"), ("field4d", "65537")])
def test_critical_with_columns_cut_short(run_cli, monkeypatch, filtration, name, coeff):
    # A small budget leaves thousands of columns with rows, and their
    # coefficients, that the reduction, here on several threads, has to look at
    # itself; their address follows the coefficients of the rows before.
    arr = VOLUMES[name]()
    expected = run_cli(arr, filtration, "--coeff", coeff, REFERENCE)
    for budget in ("0", "2"):
        monkeypatch.setenv("CRIPSER_EXPAND", budget)
        for threads in ("1", "0"):
            got = run_cli(arr, filtration, "--coeff", coeff, "--critical", "--threads", threads)
            np.testing.assert_array_equal(got, expected, err_msg=f"budget {budget}, --threads {threads}")
    if filtration == "V" and name == "field4d":
        # Exercise the 4D split path when D^1 has 0 cuts while D^2 has lazy tails (D2 cuts > 0).
        tiny = np.random.default_rng(49).random((2, 2, 2, 3))
        monkeypatch.setenv("CRIPSER_EXPAND", "2")
        monkeypatch.setenv("CRIPSER_4D_SPLIT", "1")
        ref_tiny = run_cli(tiny, "V", "--coeff", coeff, REFERENCE)
        for threads in ("1", "0"):
            got_tiny = run_cli(tiny, "V", "--coeff", coeff, "--critical", "--threads", threads)
            np.testing.assert_array_equal(got_tiny, ref_tiny, err_msg=f"4D split D2-cut, --threads {threads}")


def test_critical_selection(run_cli_process, monkeypatch):
    volume = datasets.uniform_noise((12, 13, 14), seed=15)

    def critical(*options):
        result = run_cli_process(volume, "V", "--verbose", *options)
        result.check_returncode()
        return MARKER in result.stdout

    assert critical()  # the default
    assert critical("--critical")
    assert not critical("--no-critical")
    assert critical("--no-critical", "--critical")  # the last flag decides
    assert critical("--coeff", "3")  # over F_p as well
    for value in ("1", "yes", " TRUE ", "on"):
        monkeypatch.setenv("CRIPSER_CRITICAL", value)
        assert critical("--no-critical"), value
    for value in ("0", "no", "False", "off"):
        monkeypatch.setenv("CRIPSER_CRITICAL", value)
        assert not critical() and not critical("--critical"), value
    for value in ("", "maybe"):  # not understood: the flags decide
        monkeypatch.setenv("CRIPSER_CRITICAL", value)
        assert critical() and not critical("--no-critical"), value


def test_critical_leaves_input_to_default(run_cli, run_cli_process):
    # 2D input, and 1D input with a periodic axis.
    for shape, options in (((20, 21), []), ((20,), ["--periodic"])):
        arr = datasets.uniform_noise(shape, seed=12)
        result = run_cli_process(arr, "V", "--verbose", "--critical", *options)
        assert result.returncode == 0 and MARKER not in result.stdout
        np.testing.assert_array_equal(run_cli(arr, "V", "--critical", *options),
                                      run_cli(arr, "V", REFERENCE, *options))
