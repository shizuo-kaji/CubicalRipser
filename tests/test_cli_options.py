# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""The programs: the options, the files they read and write, and the errors."""

import re
import struct

import numpy as np
import pytest

import cripser
from cripser import datasets


# The output is the table of Python, row for row; a threshold of -inf leaves
# nothing, not even the frame of the embedding.
@pytest.mark.parametrize("filtration", ["V", "T"])
def test_options_give_the_table_of_python(run_cli, filtration):
    compute = cripser.computePH if filtration == "V" else cripser.computePH_T
    for shape in ((20,), (12, 13), (6, 7, 5), (3, 4, 3, 3)):
        arr = datasets.uniform_noise(shape, levels=5, seed=12)
        for options in ({}, {"maxdim": 0}, {"embedded": True}, {"top_dim": True}, {"threshold": 0.5},
                        {"threshold": -0.5, "embedded": True, "top_dim": True},
                        {"threshold": -np.inf, "embedded": True}, {"periodic": True, "maxdim": 4},
                        {"periodic": True, "top_dim": True}, {"periodic": True, "embedded": True}):
            flags = [part for name, value in options.items()
                     for part in ([f"--{name}"] if value is True else [f"--{name}", str(value)])]
            for order in "CF":
                table = run_cli(np.asarray(arr, order=order), filtration, *flags)
                np.testing.assert_array_equal(table, compute(arr, **options), err_msg=f"{shape}, {flags}")


def test_npy_output(run_cli_process, tmp_path):
    # Only T connects the two diagonal minima before the saddle at value 3.
    for order in "CF":
        image = np.array([[0, 3, 5], [4, 1, 6]], dtype=np.float64, order=order)
        expected = [[0, 1, 3, 1, 1, 0, 0, 1, 0], [0, 0, np.finfo(np.float64).max, 0, 0, 0, -1, -1, -1]]
        for filtration, rows in (("V", expected), ("T", expected[1:])):
            run_cli_process(image, filtration, output_name="output.npy").check_returncode()
            pairs = np.load(tmp_path / "output.npy", allow_pickle=False)
            assert pairs.dtype == np.float64
            np.testing.assert_array_equal(pairs, rows)


def test_dipha_perseus_csv_input(run_cli, run_cli_process, tmp_path):
    # Axis 0 varies fastest. The minimum is at (2, 0), and only V sees
    # a second component, which merges at (1, 0). Perseus -1 excludes a cell.
    expected = [[0, 1, 3, 1, 1, 0, 1, 0, 0], [0, 0, 7, 2, 0, 0, -1, -1, -1]]
    short = "fewer values than the header states"
    for ext, data, cut, message in [
        ("complex", struct.pack("<6q6d", 8067171840, 1, 6, 2, 3, 2, 5, 3, 0, 6, 1, 4), 8, short),
        ("txt", b"2\n3\n2\n5\n3\n0\n-1\n1\n4\n", 2, short),
        ("csv", b"5,3,0\n6,1,4\n", 3, "row 2 has 2 values, not 3"),
    ]:
        src = tmp_path / f"input.{ext}"
        src.write_bytes(data)
        for filtration, rows in (("V", expected), ("T", expected[1:])):
            table = run_cli(src, filtration, "--threshold", "7")
            np.testing.assert_array_equal(table, rows, err_msg=f"{ext}, {filtration}")

        src.write_bytes(data[:-cut])  # Drop the last value.
        result = run_cli_process(src, "V", output_name="invalid.csv")
        assert result.returncode == 1 and message in result.stderr, (ext, result.stderr)
        assert not (tmp_path / "invalid.csv").exists(), ext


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


# --print lists the rows of the output file, with the same locations.
def test_print_shows_the_output_table(tmp_path, run_cli_process):
    for shape, options in (((30, 31), []), ((5, 6, 7), ["--embedded"]), ((4, 5, 4, 5), ["--top_dim"])):
        arr = datasets.uniform_noise(shape, seed=4)
        result = run_cli_process(arr, "T", "--print", *options)
        result.check_returncode()
        table = np.loadtxt(tmp_path / "output.csv", delimiter=",", ndmin=2)
        lines = [line for line in result.stdout.splitlines() if re.match(r"dim \d+ \[", line)]
        assert len(lines) == len(table) > 0
        for line, row in zip(lines, table):
            numbers = re.findall(r"-?(?:inf|\d+(?:\.\d+)?(?:e[+-]?\d+)?)", line)
            np.testing.assert_allclose([float(x) for x in numbers], row, rtol=1e-5)


def test_algorithm_option_keeps_top_dim(run_cli):
    arr = datasets.uniform_noise((9, 10), seed=1)
    top = run_cli(arr, "V", "--top_dim")
    assert len(top) > 0 and np.all(top[:, 0] == 1)
    for options in (["--top_dim", "-a", "link_find"], ["-a", "link_find", "--top_dim"]):
        np.testing.assert_array_equal(run_cli(arr, "V", *options), top)


# Both programs parse the options with the same code.
def test_numeric_options(run_cli, run_cli_process):
    arr = datasets.uniform_noise((6, 7, 5), seed=2)
    arr[0, 0, 0] = np.finfo(np.float64).max  # never enters without a threshold
    plain = run_cli(arr, "V")
    # inf means no threshold, as in Python; maxdim is bounded by the input.
    np.testing.assert_array_equal(run_cli(arr, "V", "--threshold", "inf"), plain)
    np.testing.assert_array_equal(run_cli(arr, "V", "--maxdim", "256"), plain)
    np.testing.assert_array_equal(
        run_cli(arr, "V", "-t", "+5.0e-1", "-m", " +0 ", "-mc", "0", "-c", "20", "--threads", "+1"),
        run_cli(arr, "V", "--threshold", "0.5", "--maxdim", "0"))
    for option, value, message in [
        ("--maxdim", "0.9", "Invalid maxdim value"), ("-m", "1oops", "Invalid maxdim value"),
        ("--threshold", "2e", "Invalid threshold value"), ("-mc", "1x", "Invalid min recursion value"),
        ("--cache_size", "20 30", "Invalid cache size value"), ("--threads", "1.5", "Invalid threads value"),
        ("--threshold", "nan", "threshold must not be NaN"), ("--maxdim", "-1", "maxdim must not be negative"),
    ]:
        result = run_cli_process(arr, "T", option, value)
        assert result.returncode == 1 and message in result.stderr


def test_nan_input_is_an_error(run_cli_process):
    arr = datasets.uniform_noise((4, 3, 5), seed=4)
    arr[1, 2, 3] = np.nan
    for filtration in "VT":
        result = run_cli_process(arr, filtration, "--maxdim", "0")
        assert result.returncode == 1
        assert "input value at index (1, 2, 3) is NaN, which has no place in a filtration" in result.stderr
