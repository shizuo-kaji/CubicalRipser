"""The computation from critical cells (the default, --critical, critical=True)
must give what the reduction of every cell (--no-critical, critical=False)
gives, on any thread count."""

import os

import numpy as np
import pytest

import cripser
from cripser import datasets


# Printed with --verbose by the computation from critical cells only.
MARKER = "ends of the critical edges"


# The reference: the reduction of every cell.
REFERENCE = "--no-critical"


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
# three workers the scan and the reduction of all but the thin and the small
# one run on several threads.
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
}


def _compute(arr, **options):
    # The raw table: deaths at DBL_MAX are kept, not turned into inf.
    return cripser.compute_ph(arr, inf_cutoff=False, **options)


def _same(got, expected, err_msg=""):
    # Byte for byte, so that the sign of a zero counts too.
    if isinstance(expected, tuple):  # representatives=True
        _same(got[0], expected[0], err_msg)
        assert got[1] == expected[1], err_msg
        return
    np.testing.assert_array_equal(got, expected, err_msg=err_msg)
    assert got.dtype == expected.dtype and got.tobytes() == expected.tobytes(), err_msg


# The keyword selects the computation from Python, on n_threads workers; the
# default call takes it on every core.
@pytest.mark.parametrize("filtration", ["V", "T"])
@pytest.mark.parametrize("name", sorted(set(VOLUMES) - {"small"}))
def test_critical_matches_default(filtration, name):
    arr = VOLUMES[name]()
    expected = _compute(arr, filtration=filtration, critical=False)
    assert len(expected) > 0
    _same(_compute(arr, filtration=filtration), expected, "default")
    for n_threads in (1, 3):
        got = _compute(arr, filtration=filtration, n_threads=n_threads)
        _same(got, expected, f"n_threads={n_threads}")


# With the options the computation handles, and with those that take other
# paths (top_dim, periodic, representatives), which the keyword must leave
# alone.
@pytest.mark.parametrize("filtration", ["V", "T"])
@pytest.mark.parametrize("name, options", [
    *((name, options) for name in ("levels", "levels4d", "smooth") for options in (
        {"maxdim": 0}, {"maxdim": 1}, {"embedded": True}, {"threshold": 1.0})),
    ("levels4d", {"maxdim": 2}),  # for 3D input, every dimension: the default
    ("checkerboard4d", {"maxdim": 1}),
    ("levels", {"top_dim": True}),  # on "small", V has no class in the top dimension
    ("small", {"periodic": True}),
    ("small", {"representatives": True}),
], ids=lambda o: o if isinstance(o, str) else ",".join(f"{k}={v}" for k, v in o.items()))
def test_critical_matches_default_with_options(filtration, name, options):
    arr = checkerboard4d() if name == "checkerboard4d" else VOLUMES[name]()
    expected = _compute(arr, filtration=filtration, critical=False, **options)
    assert len(expected[0] if isinstance(expected, tuple) else expected) > 0
    for n_threads in (3, 0):
        got = _compute(arr, filtration=filtration, n_threads=n_threads, **options)
        _same(got, expected, f"n_threads={n_threads}")


@pytest.mark.parametrize("filtration", ["V", "T"])
@pytest.mark.parametrize("arr, options", [
    (np.zeros((1, 1, 1)), {}),
    (np.zeros((5, 4, 3)), {}),
    (np.zeros((3, 3, 2, 2)), {}),
    (np.ones((4, 4, 4)), {"threshold": 1.0}),  # no cell enters
    (np.arange(24.0).reshape(1, 1, 24) % 5, {}),
    (np.arange(64.0).reshape(4, 4, 4) % 3, {"embedded": True}),
], ids=["point", "constant", "constant4d", "empty", "line", "embedded"])
def test_critical_on_small_input(filtration, arr, options):
    expected = _compute(arr, filtration=filtration, critical=False, **options)
    for n_threads in (1, 0):
        got = _compute(arr, filtration=filtration, n_threads=n_threads, **options)
        _same(got, expected, f"n_threads={n_threads}")


# The budget is read once per process, so this runs the CLI.
@pytest.mark.parametrize("filtration", ["V", "T"])
@pytest.mark.parametrize("name", ["smooth", "levels4d"])
def test_critical_with_columns_cut_short(run_cli, monkeypatch, filtration, name):
    # A small budget leaves thousands of columns with rows that the reduction,
    # here on several threads, has to look at itself.
    arr = VOLUMES[name]()
    expected = run_cli(arr, filtration, REFERENCE)
    for budget in ("0", "2"):
        monkeypatch.setenv("CRIPSER_EXPAND", budget)
        for threads in ("1", "0"):
            got = run_cli(arr, filtration, "--critical", "--threads", threads)
            np.testing.assert_array_equal(got, expected, err_msg=f"budget {budget}, --threads {threads}")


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


@pytest.mark.parametrize("filtration", ["V", "T"])
def test_critical_cli_matches_default(run_cli, filtration):
    # The flags reach the same computation as the keyword.
    arr = VOLUMES["levels"]()
    expected = run_cli(arr, filtration, REFERENCE)
    for threads in ("1", "0"):
        got = run_cli(arr, filtration, "--critical", "--threads", threads)
        np.testing.assert_array_equal(got, expected, err_msg=f"--threads {threads}")


@pytest.mark.parametrize("filtration", ["V", "T"])
def test_critical_leaves_input_to_default(run_cli, run_cli_process, filtration):
    def check(arr, *options):
        result = run_cli_process(arr, filtration, "--verbose", "--critical", *options)
        result.check_returncode()
        assert MARKER not in result.stdout
        np.testing.assert_array_equal(run_cli(arr, filtration, "--critical", *options),
                                      run_cli(arr, filtration, REFERENCE, *options))

    # 2D input and periodic axes.
    check(datasets.uniform_noise((20, 21), seed=12))
    check(datasets.uniform_noise((9, 10, 11), seed=13), "--periodic")


@pytest.mark.parametrize("filtration", ["V", "T"])
def test_critical_keyword_in_torch(filtration):
    torch = pytest.importorskip("torch")
    arr = VOLUMES["smooth"]()
    tables, gradients = [], []
    for options in ({"critical": False}, {"n_threads": 0}):
        x = torch.tensor(arr, requires_grad=True)
        ph = cripser.compute_ph_torch(x, filtration=filtration, **options)
        cripser.finite_lifetimes(ph).sum().backward()
        tables.append(ph.detach())
        gradients.append(x.grad)
    assert torch.equal(tables[0], tables[1])
    assert torch.equal(gradients[0], gradients[1])
