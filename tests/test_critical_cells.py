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


@pytest.fixture(autouse=True)
def flag_selects_the_computation(monkeypatch):
    # The variable would override the flags in both runs of a comparison.
    # Each CLI run is a new process, which reads it anew.
    monkeypatch.delenv("CRIPSER_CRITICAL", raising=False)


# The extension reads the variable once per process, the first time it is
# needed, so deleting it cannot undo it for the Python functions: with it set
# at the start, both runs of a comparison would take the same computation.
in_process = pytest.mark.skipif(
    "CRIPSER_CRITICAL" in os.environ,
    reason="CRIPSER_CRITICAL is set: the Python functions take one computation for both runs")


def checkerboard4d():
    x, y, z, w = np.indices((18, 18, 18, 18))
    return (2 * ((z + w) % 2) + (w % 2)).astype(np.float64)


# The integer volumes have many equal values, so the tie rules matter.  With
# three workers the scan and the reduction of all but the thin one run on
# several threads.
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
}


@pytest.mark.parametrize("filtration", ["V", "T"])
@pytest.mark.parametrize("name", sorted(VOLUMES))
def test_critical_matches_default(run_cli, filtration, name):
    arr = VOLUMES[name]()
    expected = run_cli(arr, filtration, REFERENCE)
    assert len(expected) > 0
    for threads in ("1", "3", "0"):
        got = run_cli(arr, filtration, "--critical", "--threads", threads)
        np.testing.assert_array_equal(got, expected, err_msg=f"--threads {threads}")


@pytest.mark.parametrize("filtration", ["V", "T"])
@pytest.mark.parametrize("name", ["levels", "levels4d", "smooth"])
@pytest.mark.parametrize("options", [
    ["--maxdim", "0"], ["--maxdim", "1"], ["--maxdim", "2"], ["--embedded"],
    ["--threshold", "1"],
], ids=" ".join)
def test_critical_matches_default_with_options(run_cli, filtration, name, options):
    arr = VOLUMES[name]()
    expected = run_cli(arr, filtration, REFERENCE, *options)
    assert len(expected) > 0
    got = run_cli(arr, filtration, *options, "--critical", "--threads", "3")
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("filtration", ["V", "T"])
@pytest.mark.parametrize("volume, options", [
    # More than 2^16 critical cells of one dimension: their list is sorted on
    # several threads.
    (lambda: datasets.uniform_noise((48, 50, 52), seed=14), []),
    (checkerboard4d, ["--maxdim", "1"]),
], ids=["noise", "checkerboard4d"])
def test_critical_with_long_lists(run_cli, filtration, volume, options):
    arr = volume()
    expected = run_cli(arr, filtration, REFERENCE, *options)
    for threads in ("3", "0"):
        got = run_cli(arr, filtration, *options, "--critical", "--threads", threads)
        np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("filtration", ["V", "T"])
@pytest.mark.parametrize("name", ["smooth", "levels4d"])
@pytest.mark.parametrize("budget", ["0", "2"])
def test_critical_with_columns_cut_short(run_cli, monkeypatch, filtration, name, budget):
    # A small budget leaves thousands of columns with rows that the reduction,
    # here on several threads, has to look at itself.
    arr = VOLUMES[name]()
    expected = run_cli(arr, filtration, REFERENCE)
    monkeypatch.setenv("CRIPSER_EXPAND", budget)
    for threads in ("1", "0"):
        got = run_cli(arr, filtration, "--critical", "--threads", threads)
        np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("filtration", ["V", "T"])
@pytest.mark.parametrize("arr, options", [
    (np.zeros((1, 1, 1)), []),
    (np.zeros((5, 4, 3)), []),
    (np.zeros((3, 3, 2, 2)), []),
    (np.ones((4, 4, 4)), ["--threshold", "1"]),  # no cell enters
    (np.arange(24.0).reshape(1, 1, 24) % 5, []),
    (np.arange(64.0).reshape(4, 4, 4) % 3, ["--embedded"]),
], ids=["point", "constant", "constant4d", "empty", "line", "embedded"])
def test_critical_on_small_input(run_cli, filtration, arr, options):
    expected = run_cli(arr, filtration, REFERENCE, *options)
    for threads in ("1", "0"):
        got = run_cli(arr, filtration, *options, "--critical", "--threads", threads)
        np.testing.assert_array_equal(got, expected)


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


# critical=True (the default) selects the same computation from Python, on
# n_threads workers.
@in_process
@pytest.mark.parametrize("filtration", ["V", "T"])
@pytest.mark.parametrize("name", ["levels", "smooth", "fortran", "levels4d"])
def test_critical_keyword_matches_default(filtration, name):
    arr = VOLUMES[name]()
    expected = cripser.compute_ph(arr, filtration=filtration, critical=False)
    assert np.array_equal(cripser.compute_ph(arr, filtration=filtration), expected)
    for n_threads in (1, 3, 0):
        got = cripser.compute_ph(arr, filtration=filtration, critical=True,
                                 n_threads=n_threads)
        np.testing.assert_array_equal(got, expected, err_msg=f"n_threads={n_threads}")
    raw = cripser.computePH_T if filtration == "T" else cripser.computePH
    np.testing.assert_array_equal(raw(arr, n_threads=0), raw(arr, critical=False))


# With the options the computation handles, and with those that take other
# paths (top_dim, periodic, representatives).
@in_process
@pytest.mark.parametrize("filtration", ["V", "T"])
@pytest.mark.parametrize("options", [
    {"maxdim": 0}, {"maxdim": 1}, {"embedded": True}, {"threshold": 1.0},
    {"top_dim": True}, {"periodic": True}, {"representatives": True},
], ids=lambda o: ",".join(f"{k}={v}" for k, v in o.items()))
def test_critical_keyword_with_options(filtration, options):
    arr = VOLUMES["levels"]()
    expected = cripser.compute_ph(arr, filtration=filtration, critical=False, **options)
    got = cripser.compute_ph(arr, filtration=filtration, critical=True, n_threads=3,
                             **options)
    if options.get("representatives"):
        np.testing.assert_array_equal(got[0], expected[0])
        assert got[1] == expected[1]
    else:
        np.testing.assert_array_equal(got, expected)


@in_process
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
