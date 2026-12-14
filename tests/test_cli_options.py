"""Options of the CLI programs."""

import re

import numpy as np
import pytest

from cripser import datasets


@pytest.mark.parametrize("filtration", ["V", "T"])
@pytest.mark.parametrize("order", ["C", "F"])
def test_cli_npy_output(run_cli_process, tmp_path, filtration, order):
    # Only T connects the two diagonal minima before the saddle at value 3.
    image = np.array([[0, 3, 5], [4, 1, 6]], dtype=np.float64, order=order)
    run_cli_process(image, filtration, output_name="output.npy").check_returncode()
    pairs = np.load(tmp_path / "output.npy", allow_pickle=False)
    expected = [[0, 0, np.finfo(np.float64).max, 0, 0, 0, -1, -1, -1]]
    if filtration == "V":
        expected.insert(0, [0, 1, 3, 1, 1, 0, 0, 1, 0])
    assert pairs.dtype == np.float64
    np.testing.assert_array_equal(pairs, expected)


@pytest.mark.parametrize("version,length_bytes", [((1, 0), 2), ((2, 0), 4)])
def test_cli_padded_npy_header(run_cli_process, tmp_path, version, length_bytes):
    image = np.array([0., 2., 1.])
    magic = np.lib.format.magic(*version)
    # Align data at offset 256 so the low byte of HEADER_LEN exceeds 127.
    header_len = 256 - len(magic) - length_bytes
    fields = {"descr": image.dtype.str, "fortran_order": False, "shape": image.shape}
    header = repr(fields).encode("ascii").ljust(header_len - 1) + b"\n"
    src = tmp_path / "padded.npy"
    src.write_bytes(magic + header_len.to_bytes(length_bytes, "little") + header + image.tobytes())
    np.testing.assert_array_equal(np.load(src, allow_pickle=False), image)
    run_cli_process(src, "V", output_name="output.npy").check_returncode()
    pairs = np.load(tmp_path / "output.npy", allow_pickle=False)
    np.testing.assert_array_equal(pairs[:, :3], [[0, 1, 2], [0, 0, np.finfo(float).max]])


def test_cli_rejects_incomplete_npy_data(run_cli_process, tmp_path):
    src = tmp_path / "incomplete.npy"
    np.save(src, np.array([0., 2., 1.]))
    with src.open("r+b") as stream:
        stream.truncate(src.stat().st_size - 1)
    result = run_cli_process(src, "V")
    assert result.returncode == 1
    assert "fewer values than the npy header states" in result.stderr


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


# Both programs parse the options with the same code.
@pytest.mark.parametrize("option,value,name,filtration", [
    ("--maxdim", "0.9", "maxdim", "V"),
    ("-m", "1oops", "maxdim", "T"),
    ("--threshold", "2e", "threshold", "V"),
    ("-mc", "1x", "min recursion", "T"),
    ("--cache_size", "20 30", "cache size", "V"),
    ("--threads", "1.5", "threads", "T"),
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
@pytest.mark.parametrize("shape, options", [
    ((30, 31), []), ((5, 6, 7), ["--embedded"]), ((4, 5, 4, 5), ["--top_dim"]),
])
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


@pytest.mark.parametrize("filtration", ["V", "T"])
@pytest.mark.parametrize("periodic", [False, True])
def test_embedded_1d_input(run_cli_process, tmp_path, filtration, periodic):
    # The CLI embeds a 1D input in the line (or the circle), as Python does.
    import cripser

    arr = datasets.uniform_noise((20,), seed=6)
    options = ["--embedded", "--maxdim", "1"] + (["--periodic"] if periodic else [])
    run_cli_process(arr, filtration, *options, output_name="output.npy").check_returncode()
    pairs = np.load(tmp_path / "output.npy", allow_pickle=False)
    compute = cripser.computePH if filtration == "V" else cripser.computePH_T
    expected = compute(arr, maxdim=1, embedded=True, periodic=periodic)
    np.testing.assert_array_equal(pairs, expected)
    # The two ends of the line are born at -DBL_MAX; the circle has none.
    born_outside = np.sum(pairs[:, 1] == -np.finfo(np.float64).max)
    assert born_outside == (0 if periodic else 2)


@pytest.mark.parametrize("filtration", ["V", "T"])
@pytest.mark.parametrize("shape,index", [((5, 6), (1, 2)), ((4, 3, 5), (1, 2, 3))])
@pytest.mark.parametrize("options", [[], ["--embedded"], ["--top_dim"]])
def test_nan_input_is_an_error(run_cli_process, filtration, shape, index, options):
    arr = datasets.uniform_noise(shape, seed=4)
    arr[index] = np.nan
    result = run_cli_process(arr, filtration, "--maxdim", "0", *options)
    assert result.returncode == 1
    assert f"input value at index {index} is NaN, which has no place in a filtration" in result.stderr
