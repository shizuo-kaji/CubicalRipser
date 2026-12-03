import numpy as np
import pytest

from cripser.image_loader import (
    detect_format,
    load_dipha_complex,
    save_dipha_complex,
    load_perseus,
    save_perseus,
    load_image,
    load_series,
    save_image,
)


def test_detect_format():
    assert detect_format("a.npy") == "numpy"
    assert detect_format("a.complex") == "dipha"
    assert detect_format("a.txt") == "perseus"
    assert detect_format("a.dcm") == "dicom"
    assert detect_format("a.nrrd") == "nrrd"
    assert detect_format("a.jpg") == "image"


def test_dipha_roundtrip_no_transpose(tmp_path):
    arr = np.arange(12, dtype=np.float64).reshape(3, 4)
    fn = tmp_path / "arr.complex"
    save_dipha_complex(arr, fn, transpose_for_dipha=False)
    out = load_dipha_complex(fn, transpose_to_numpy=False)
    np.testing.assert_array_equal(out, arr)


@pytest.mark.parametrize("shape", [(5,), (3, 4), (2, 3, 4), (2, 3, 4, 5)])
def test_dipha_default_axis_order(tmp_path, shape):
    # The file holds the values with axis 0 fastest, as the CLI reads them.
    arr = np.arange(np.prod(shape), dtype=np.float64).reshape(shape)
    fn = tmp_path / "arr.complex"
    save_image(arr, fn)
    payload = np.frombuffer(fn.read_bytes()[8 * (4 + len(shape)):], dtype=np.float64)
    np.testing.assert_array_equal(payload, arr.ravel(order="F"))
    np.testing.assert_array_equal(load_image(fn), arr)
    np.testing.assert_array_equal(load_dipha_complex(fn), arr)


def test_dipha_roundtrip_with_dipha_transpose(tmp_path):
    arr = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
    fn = tmp_path / "arr_dipha.complex"
    save_dipha_complex(arr, fn, transpose_for_dipha=True)
    out = load_dipha_complex(fn, transpose_to_numpy=True)
    np.testing.assert_array_equal(out, arr)


def test_perseus_roundtrip(tmp_path):
    arr = np.array([[0.0, 1.5, 2.0], [3.0, 4.0, 5.0]])
    fn = tmp_path / "arr.txt"
    save_perseus(arr, fn)
    out = load_perseus(fn)
    np.testing.assert_allclose(out, arr)


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        ("3\n2\n3\n", "expected 3 axis lengths, got 2"),
        ("1\n3\n4\n5\n", "expected 3 values, got 2"),
        ("1\n-1\n4\n5\n", "axis lengths must be nonnegative"),
        ("2\n4294967296\n4294967296\n", "expected 18446744073709551616 values, got 0"),
    ],
)
def test_load_image_rejects_invalid_perseus(tmp_path, contents, message):
    path = tmp_path / "incomplete.txt"
    path.write_text(contents)
    with pytest.raises(ValueError, match=message):
        load_image(path)


def test_perseus_zero_length_axis_roundtrip(tmp_path):
    path = tmp_path / "empty.txt"
    arr = np.empty((2, 0))
    save_perseus(arr, path)
    np.testing.assert_array_equal(load_perseus(path), arr)


def test_perseus_explicit_minus_one(tmp_path):
    path = tmp_path / "sentinel.txt"
    path.write_text("2\n2\n2\n4\n-1\n5\n6\n99\n")
    np.testing.assert_array_equal(load_image(path), [[4, 5], [0, 6]])
    np.testing.assert_array_equal(load_perseus(path, replace_minus_one_with=np.inf), [[4, 5], [np.inf, 6]])


def test_load_series_numeric_sort(tmp_path):
    a = np.full((2, 2), 2, dtype=np.float64)
    b = np.full((2, 2), 10, dtype=np.float64)
    np.save(tmp_path / "slice_10.npy", b)
    np.save(tmp_path / "slice_2.npy", a)

    out = load_series(tmp_path, input_extension=".npy", numeric_sort=True)
    assert out.shape == (2, 2, 2)
    np.testing.assert_array_equal(out[0], a)
    np.testing.assert_array_equal(out[1], b)


def test_save_image_and_load_image_perseus(tmp_path):
    arr = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
    fn = tmp_path / "saved.txt"
    save_image(arr, fn)
    out = load_image(fn)
    np.testing.assert_allclose(out, arr)
