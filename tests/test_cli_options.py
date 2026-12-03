"""Options of the CLI programs."""

import re

import numpy as np
import pytest

from cripser import datasets


@pytest.mark.parametrize("filtration", ["V", "T"])
def test_algorithm_option_keeps_top_dim(run_cli, filtration):
    arr = datasets.uniform_noise((9, 10), seed=1)
    top = run_cli(arr, filtration, "--top_dim")
    assert len(top) > 0 and np.all(top[:, 0] == 1)
    for options in (["--top_dim", "-a", "link_find"], ["-a", "link_find", "--top_dim"]):
        np.testing.assert_array_equal(run_cli(arr, filtration, *options), top)


@pytest.mark.parametrize("filtration", ["V", "T"])
def test_threshold_and_maxdim_are_checked_as_in_python(run_cli, run_cli_process, filtration):
    arr = datasets.uniform_noise((6, 7, 5), seed=2)
    arr[0, 0, 0] = np.finfo(np.float64).max  # never enters without a threshold
    plain = run_cli(arr, filtration)
    # inf means no threshold, as in Python; maxdim is bounded by the input.
    np.testing.assert_array_equal(run_cli(arr, filtration, "--threshold", "inf"), plain)
    np.testing.assert_array_equal(run_cli(arr, filtration, "--maxdim", "256"), plain)
    for options, message in ((["--threshold", "nan"], "threshold must not be NaN"),
                             (["--maxdim", "-1"], "maxdim must not be negative")):
        result = run_cli_process(arr, filtration, *options)
        assert result.returncode == 1 and message in result.stderr


@pytest.mark.parametrize("filtration", ["V", "T"])
@pytest.mark.parametrize("option,value,name", [
    ("--maxdim", "0.9", "maxdim"),
    ("-m", "1oops", "maxdim"),
    ("--threshold", "2e", "threshold"),
    ("-mc", "1x", "min recursion"),
    ("--cache_size", "20 30", "cache size"),
    ("--threads", "1.5", "threads"),
])
def test_numeric_options_reject_trailing_characters(run_cli_process, filtration, option, value, name):
    result = run_cli_process(np.array([0., 1.]), filtration, option, value)
    assert result.returncode == 1
    assert f"Invalid {name} value" in result.stderr


@pytest.mark.parametrize("filtration", ["V", "T"])
def test_numeric_options_accept_complete_numbers(run_cli, filtration):
    arr = np.array([0., 2., 1.])
    expected = run_cli(arr, filtration, "--threshold", "1.5")
    actual = run_cli(arr, filtration, "-t", "+1.5e0", "-m", " +0 ", "-mc", "0",
                     "-c", "20", "--threads", "+1")
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("filtration", ["V", "T"])
@pytest.mark.parametrize("shape", [(30, 31), (5, 6, 7), (4, 5, 4, 5)])
@pytest.mark.parametrize("options", [[], ["--embedded"], ["--top_dim"]])
def test_print_shows_the_output_table(tmp_path, run_cli_process, filtration, shape, options):
    # --print lists the rows of the output file, with the same locations.
    arr = datasets.uniform_noise(shape, seed=4)
    result = run_cli_process(arr, filtration, "--print", *options)
    result.check_returncode()
    table = np.loadtxt(tmp_path / "output.csv", delimiter=",", ndmin=2)
    lines = [line for line in result.stdout.splitlines() if re.match(r"dim \d+ \[", line)]
    assert len(lines) == len(table) > 0
    k = 4 if len(shape) == 4 else 3
    for line, row in zip(lines, table):
        dim, rest = line[4:].split(" [", 1)
        values, rest = rest.split(") birth loc. (", 1)
        birth_loc, death_loc = rest.rstrip(")").split("), death loc. (")
        assert int(dim) == row[0]
        np.testing.assert_allclose([float(v) for v in values.split(",")], row[1:3], rtol=1e-5)
        assert [int(c) for c in birth_loc.split(",")] == list(row[3 : 3 + k])
        assert [int(c) for c in death_loc.split(",")] == list(row[3 + k : 3 + 2 * k])
