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


@pytest.mark.parametrize("filename", ["MR_small_RLE.dcm", "MR_small_bigendian.dcm"])
def test_load_dicom_transfer_syntax_and_calibration(tmp_path, filename):
    pydicom = pytest.importorskip("pydicom")
    from pydicom.data import get_testdata_file

    # These fixtures ship with pydicom. Both encode the same 64x64 image.
    ref = pydicom.dcmread(get_testdata_file(filename, download=False))
    pixels = ref.pixel_array.copy()
    ref.RescaleSlope, ref.RescaleIntercept = 2.5, -1000
    path = tmp_path / "calibrated.dcm"
    ref.save_as(path)
    result, meta = load_image(path, return_metadata=True)
    assert meta["dicom_dataset"].file_meta.TransferSyntaxUID == ref.file_meta.TransferSyntaxUID
    np.testing.assert_array_equal(result, pixels.astype(np.float64) * 2.5 - 1000)

    output_path = tmp_path / "saved.dcm"
    save_image(result, output_path, dicom_reference=meta["dicom_dataset"])
    np.testing.assert_array_equal(load_image(output_path), result)


@pytest.mark.parametrize("signed", [False, True])
def test_save_dicom_fractional_intercept_roundtrip(tmp_path, signed):
    pydicom = pytest.importorskip("pydicom")
    from pydicom.data import get_testdata_file

    ref = pydicom.dcmread(get_testdata_file("CT_small.dcm", download=False))
    ref.PixelRepresentation = int(signed)
    ref.BitsStored, ref.HighBit = 12, 11
    ref.RescaleSlope, ref.RescaleIntercept = 1, 0.1
    bounds = (-2048, 2047) if signed else (0, 4095)
    pixels = np.array([[4, bounds[0]], [0, bounds[1]]], dtype="<i2" if signed else "<u2")
    ref.Rows, ref.Columns = pixels.shape
    ref.PixelData = pixels.tobytes()
    source = tmp_path / "source.dcm"
    ref.save_as(source)

    calibrated = load_image(source)
    saved = tmp_path / "saved.dcm"
    save_image(calibrated, saved, dicom_reference=source)
    np.testing.assert_array_equal(pydicom.dcmread(saved).pixel_array, pixels)
    np.testing.assert_array_equal(load_image(saved), calibrated)

    volume = np.stack([calibrated, calibrated[::-1]]).astype(np.float32)
    save_image(volume, tmp_path / "slices.dcm", dicom_reference=ref)
    np.testing.assert_array_equal(load_series(tmp_path / "slices", sort=True),
                                  np.stack([calibrated, calibrated[::-1]]))
    slices = [pydicom.dcmread(path) for path in sorted((tmp_path / "slices").glob("*.dcm"))]
    assert len({ref.SOPInstanceUID, *(ds.SOPInstanceUID for ds in slices)}) == 3
    assert all(ds.SOPInstanceUID == ds.file_meta.MediaStorageSOPInstanceUID for ds in slices)
    assert slices[0].SeriesInstanceUID == slices[1].SeriesInstanceUID != ref.SeriesInstanceUID
    assert all(ds.StudyInstanceUID == ref.StudyInstanceUID for ds in slices)


@pytest.mark.parametrize(("signed", "invalid"), [(True, -2049), (True, 2048), (False, -1),
                                                  (False, 4096), (False, np.nan), (False, np.inf)])
def test_save_dicom_rejects_unrepresentable_series_before_writing(tmp_path, signed, invalid):
    pydicom = pytest.importorskip("pydicom")
    from pydicom.data import get_testdata_file

    ref = pydicom.dcmread(get_testdata_file("CT_small.dcm", download=False))
    ref.PixelRepresentation = int(signed)
    ref.BitsStored, ref.HighBit = 12, 11
    ref.RescaleSlope, ref.RescaleIntercept = -2, 0.1
    calibrated = np.array([[[1]], [[invalid]]]) * -2 + 0.1
    with pytest.raises(ValueError, match="stored pixel values"):
        save_image(calibrated, tmp_path / "series.dcm", dicom_reference=ref)
    assert not (tmp_path / "series").exists()


def test_dicom_enhanced_frames_and_modality_lut(tmp_path):
    pydicom = pytest.importorskip("pydicom")
    from pydicom.data import get_testdata_file
    from pydicom.dataset import Dataset

    ds = pydicom.dcmread(get_testdata_file("CT_small.dcm", download=False))
    ds.Rows, ds.Columns = 2, 2
    pixels = np.arange(8, dtype="<i2").reshape(2, 2, 2)
    ds.NumberOfFrames = 2
    ds.PixelData = pixels.tobytes()
    del ds.RescaleIntercept, ds.RescaleSlope
    ds.PerFrameFunctionalGroupsSequence = []
    for slope in (2.5, 4):
        group, transform = Dataset(), Dataset()
        transform.RescaleSlope, transform.RescaleIntercept = slope, -10
        group.PixelValueTransformationSequence = [transform]
        ds.PerFrameFunctionalGroupsSequence.append(group)
    path = tmp_path / "enhanced.dcm"
    ds.save_as(path)
    result = load_image(path)
    np.testing.assert_array_equal(result, pixels * np.array([2.5, 4])[:, None, None] - 10)
    with pytest.raises(ValueError, match="single-frame"):
        save_image(result, tmp_path / "saved.dcm", dicom_reference=ds)

    del ds.PerFrameFunctionalGroupsSequence
    lut = Dataset()
    lut.LUTDescriptor = [4, 0, 16]
    lut.add_new(0x00283006, "OW", np.array([12, 16, 500, 1000], dtype="<u2").tobytes())
    ds.ModalityLUTSequence = [lut]
    ds.save_as(path)
    np.testing.assert_array_equal(load_image(path), [[[12, 16], [500, 1000]], [[1000, 1000], [1000, 1000]]])
    ds.NumberOfFrames = 1
    with pytest.raises(ValueError, match="linear intensity scale"):
        save_image(result[0], tmp_path / "saved.dcm", dicom_reference=ds)


@pytest.mark.parametrize("filename", ["MR_small_bigendian.dcm", "MR_small_RLE.dcm"])
def test_missing_dicom_transfer_syntax(tmp_path, filename):
    pydicom = pytest.importorskip("pydicom")
    from pydicom.data import get_testdata_file

    ds = pydicom.dcmread(get_testdata_file(filename, download=False))
    pixels = ds.pixel_array.copy()
    compressed = ds.file_meta.TransferSyntaxUID.is_compressed
    del ds.file_meta.TransferSyntaxUID
    path = tmp_path / "no_syntax.dcm"
    ds.save_as(path)
    if compressed:
        with pytest.raises(ValueError, match="TransferSyntaxUID"):
            load_image(path)
    else:
        np.testing.assert_array_equal(load_image(path), pixels)
