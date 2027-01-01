# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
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


def test_dipha_axis_order(tmp_path):
    fn = tmp_path / "arr.complex"
    for shape in [(5,), (3, 4), (2, 3, 4), (2, 3, 4, 5)]:
        arr = np.arange(np.prod(shape), dtype=np.float64).reshape(shape)
        # The file holds the values with axis 0 fastest, as the CLI reads them.
        save_image(arr, fn)
        payload = np.frombuffer(fn.read_bytes()[8 * (4 + len(shape)):], dtype=np.float64)
        np.testing.assert_array_equal(payload, arr.ravel(order="F"))
        np.testing.assert_array_equal(load_image(fn), arr)
        np.testing.assert_array_equal(load_dipha_complex(fn), arr)
        save_dipha_complex(arr, fn, transpose_for_dipha=False)
        np.testing.assert_array_equal(load_dipha_complex(fn, transpose_to_numpy=False), arr)


def test_perseus_roundtrip(tmp_path):
    fn = tmp_path / "arr.txt"
    for arr in (np.array([[0.0, 1.5, 2.0], [3.0, 4.0, 5.0]]), np.empty((2, 0))):
        for save, load in ((save_perseus, load_perseus), (save_image, load_image)):
            save(arr, fn)
            np.testing.assert_array_equal(load(fn), arr)


def test_load_image_rejects_invalid_perseus(tmp_path):
    path = tmp_path / "incomplete.txt"
    for contents, message in [
        ("3\n2\n3\n", "expected 3 axis lengths, got 2"),
        ("1\n3\n4\n5\n", "expected 3 values, got 2"),
        ("1\n-1\n4\n5\n", "axis lengths must be nonnegative"),
        ("2\n4294967296\n4294967296\n", "expected 18446744073709551616 values, got 0"),
    ]:
        path.write_text(contents)
        with pytest.raises(ValueError, match=message):
            load_image(path)


def test_perseus_explicit_minus_one(tmp_path):
    path = tmp_path / "sentinel.txt"
    path.write_text("2\n2\n2\n4\n-1\n5\n6\n99\n")
    np.testing.assert_array_equal(load_image(path), [[4, 5], [0, 6]])
    np.testing.assert_array_equal(load_perseus(path, replace_minus_one_with=np.inf), [[4, 5], [np.inf, 6]])


def _dicom(name, signed=None, slope=None, intercept=None):
    """One of the files that ship with pydicom, with 12-bit pixels if ``signed`` is given."""
    pydicom = pytest.importorskip("pydicom")
    from pydicom.data import get_testdata_file

    ds = pydicom.dcmread(get_testdata_file(name, download=False))
    if signed is not None:
        ds.PixelRepresentation = int(signed)
        ds.BitsStored, ds.HighBit = 12, 11
    if slope is not None:
        ds.RescaleSlope, ds.RescaleIntercept = slope, intercept
    return ds


def test_load_dicom_transfer_syntax_and_calibration(tmp_path):
    for filename in ("MR_small_RLE.dcm", "MR_small_bigendian.dcm"):
        ref = _dicom(filename, slope=2.5, intercept=-1000)
        pixels = ref.pixel_array.copy()
        path = tmp_path / "calibrated.dcm"
        ref.save_as(path)
        result, meta = load_image(path, return_metadata=True)
        assert meta["dicom_dataset"].file_meta.TransferSyntaxUID == ref.file_meta.TransferSyntaxUID
        np.testing.assert_array_equal(result, pixels.astype(np.float64) * 2.5 - 1000)
        output_path = tmp_path / "saved.dcm"
        save_image(result, output_path, dicom_reference=meta["dicom_dataset"])
        np.testing.assert_array_equal(load_image(output_path), result)
        # Without its transfer syntax, only an uncompressed file can be read.
        ref = _dicom(filename)
        del ref.file_meta.TransferSyntaxUID
        ref.save_as(path)
        if "RLE" in filename:
            with pytest.raises(ValueError, match="TransferSyntaxUID"):
                load_image(path)
        else:
            np.testing.assert_array_equal(load_image(path), pixels)


@pytest.mark.parametrize("signed", [False, True])
def test_save_dicom_fractional_intercept_roundtrip(tmp_path, signed):
    ref = _dicom("CT_small.dcm", signed, 1, 0.1)
    bounds = (-2048, 2047) if signed else (0, 4095)
    pixels = np.array([[4, bounds[0]], [0, bounds[1]]], dtype="<i2" if signed else "<u2")
    ref.Rows, ref.Columns = pixels.shape
    ref.PixelData = pixels.tobytes()
    source = tmp_path / "source.dcm"
    ref.save_as(source)

    import pydicom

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


def test_save_dicom_rejects_unrepresentable_series_before_writing(tmp_path):
    for signed, invalid in [(True, -2049), (True, 2048), (False, -1), (False, 4096),
                            (False, np.nan), (False, np.inf)]:
        ref = _dicom("CT_small.dcm", signed, -2, 0.1)
        calibrated = np.array([[[1]], [[invalid]]]) * -2 + 0.1
        with pytest.raises(ValueError, match="stored pixel values"):
            save_image(calibrated, tmp_path / "series.dcm", dicom_reference=ref)
        assert not (tmp_path / "series").exists()


def test_dicom_enhanced_frames_and_modality_lut(tmp_path):
    ds = _dicom("CT_small.dcm")
    from pydicom.dataset import Dataset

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


def test_grayscale_values_beyond_8_bits_are_kept(tmp_path, monkeypatch):
    Image = pytest.importorskip("PIL.Image")
    path = tmp_path / "scalar.tif"
    unsigned = np.array([[0, 255], [256, 65535]], dtype=np.uint16)
    for pixels, image in [
        *((a, Image.fromarray(a)) for a in (
            unsigned, np.array([[-7, 0], [70000, 2**31 - 1]], dtype=np.int32),
            np.array([[0.0, 0.25], [-1.5, 1e6]], dtype=np.float32))),
        (unsigned, Image.frombytes("I;16B", (2, 2), unsigned.astype(">u2").tobytes())),
    ]:
        image.save(path)
        out = load_image(path)
        assert out.dtype == pixels.dtype
        np.testing.assert_array_equal(out, pixels)
    # An older Pillow opens a 16-bit PNG in the 32-bit mode "I".
    img = Image.fromarray(unsigned.astype(np.int32))
    img.format = "PNG"
    monkeypatch.setattr(Image, "open", lambda path: img)
    out = load_image(path)
    assert out.dtype == np.uint16
    np.testing.assert_array_equal(out, unsigned)


def test_color_images_are_converted_to_8_bit_gray(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    color = Image.fromarray(np.arange(48, dtype=np.uint8).reshape(4, 4, 3))
    color.save(tmp_path / "color.png")
    np.testing.assert_array_equal(load_image(tmp_path / "color.png"), np.asarray(color.convert("L")))


def _save_pages(path, pages, **options):
    first, *others = pages
    first.save(path, save_all=True, append_images=others, **options)


def test_tiff_pages_are_stacked(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    volume = np.arange(24, dtype=np.uint16).reshape(2, 3, 4) * 1000
    path = tmp_path / "volume.tif"
    _save_pages(path, [Image.fromarray(page) for page in volume])
    out = load_image(path)
    assert out.dtype == np.uint16
    np.testing.assert_array_equal(out, volume)


def test_tiff_pages_of_different_sizes(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    page = np.arange(16, dtype=np.uint8).reshape(4, 4)
    path = tmp_path / "pages.tif"
    _save_pages(path, [Image.fromarray(page), Image.fromarray(page[:2, :2])])
    with pytest.warns(UserWarning, match="only the first is read"):
        np.testing.assert_array_equal(load_image(path), page)


@pytest.mark.filterwarnings("error")
def test_reduced_tiff_pages_are_skipped(tmp_path):
    # The smaller copies in an image pyramid are not pages of a volume.
    Image = pytest.importorskip("PIL.Image")
    for pages in (1, 2):
        volume = np.arange(32, dtype=np.uint8).reshape(2, 4, 4)[:pages]
        path = tmp_path / f"pyramid{pages}.tif"
        _save_pages(path, [Image.fromarray(page) for page in volume])
        copies = [Image.fromarray(volume[0, :n, :n]) for n in (2, 1)]
        _save_pages(path, copies, append=True, tiffinfo={254: 1})
        with Image.open(path) as img:
            assert img.n_frames == pages + 2
        np.testing.assert_array_equal(load_image(path), volume if pages > 1 else volume[0])


def _series(directory, names):
    for value, name in enumerate(names):
        path = directory / f"{name}.npy"
        path.parent.mkdir(exist_ok=True)
        np.save(path, np.full((1, 2), value))


def test_series_of_a_directory_is_in_numeric_order(tmp_path):
    _series(tmp_path, ["s1_1", "s1_2", "s1_10", "s2_1", "s10_1"])
    for inputs in (tmp_path, str(tmp_path / "s*.npy")):
        for options in ({}, {"numeric_sort": True}):
            np.testing.assert_array_equal(load_series(inputs, **options)[:, 0], np.arange(5))
    by_name = load_series(tmp_path, sort=True)[:, 0]
    np.testing.assert_array_equal(by_name, [4, 0, 2, 1, 3])
    save_image(np.zeros((1, 2)), tmp_path / "s0.txt")
    for extension in ("npy", ".NPY"):
        np.testing.assert_array_equal(load_series(tmp_path, input_extension=extension)[:, 0], np.arange(5))


def test_series_of_nested_directories_and_of_a_list(tmp_path):
    names = ["scan2/1", "scan2/3", "scan10/2"]
    _series(tmp_path, names)
    np.testing.assert_array_equal(load_series(str(tmp_path / "*" / "*.npy"))[:, 0], [0, 1, 2])
    files = [tmp_path / f"{names[i]}.npy" for i in (2, 0, 1)]
    np.testing.assert_array_equal(load_series(files)[:, 0], [2, 0, 1])
    np.testing.assert_array_equal(load_series(files, numeric_sort=True)[:, 0], [0, 2, 1])


def test_series_with_the_characters_of_a_pattern_in_a_path(tmp_path):
    directory = tmp_path / "scan [1]"
    directory.mkdir()
    _series(directory, ["s2", "s[10]"])
    np.testing.assert_array_equal(load_series(directory)[:, 0], [0, 1])
    np.testing.assert_array_equal(load_series(directory / "s[10].npy"), [1, 1])
    # Elsewhere the characters keep their meaning.
    _series(tmp_path, ["s1", "s2", "s3"])
    np.testing.assert_array_equal(load_series(tmp_path / "s[13].npy")[:, 0], [0, 2])


def test_save_uint16_image_and_slices(tmp_path):
    pytest.importorskip("PIL")
    volume = np.array([[[0, 255], [256, 65535]], [[1, 2], [3, 4]]], dtype=np.uint16)
    for ext in ("png", "tif"):
        save_image(volume[0], tmp_path / f"image.{ext}")
        image = load_image(tmp_path / f"image.{ext}")
        assert image.dtype == np.uint16
        np.testing.assert_array_equal(image, volume[0])
        save_image(volume, tmp_path / ext / f"volume.{ext}")
        np.testing.assert_array_equal(load_series(tmp_path / ext / "volume"), volume)


def test_save_image_of_small_types(tmp_path):
    pytest.importorskip("PIL")
    with pytest.warns(UserWarning, match="8-bit pixels"):
        save_image(np.array([[-1, 100]], dtype=np.int8), tmp_path / "image.png")
    np.testing.assert_array_equal(load_image(tmp_path / "image.png"), [[0, 100]])
    save_image(np.array([[0, 1024]], dtype=np.float16), tmp_path / "image.raw")
    np.testing.assert_array_equal(np.fromfile(tmp_path / "image.raw", dtype="<u2"), [0, 1024])
    with pytest.raises(ValueError, match="65535"):
        save_image(np.array([[np.inf]], dtype=np.float16), tmp_path / "image.raw")


@pytest.mark.filterwarnings("error")
def test_save_8_bit_image(tmp_path):
    pytest.importorskip("PIL")
    path = tmp_path / "image.png"
    for arr in ([[0, 1], [128, 255]], [[0.0, 1.0], [128.0, 255.0]]):
        save_image(np.array(arr), path)
        np.testing.assert_array_equal(load_image(path), arr)
    save_image(np.array([[True, False]]), path)
    np.testing.assert_array_equal(load_image(path), [[255, 0]])


def test_save_image_warns_when_8_bits_change_the_values(tmp_path):
    pytest.importorskip("PIL")
    for arr in ([[0.0, 0.5]], [[-1, 3]], [[256, 3]], [[np.nan, 1.0]]):
        for data in (np.array(arr), np.array([arr, np.zeros((1, 2))])):
            with pytest.warns(UserWarning, match="8-bit pixels"):
                save_image(data, tmp_path / "image.png")


def test_save_raw(tmp_path):
    path = tmp_path / "volume.raw"
    volume = np.array([[[0, 1], [255, 256]], [[1000, 2], [65535, 3]]])
    for order in "CF":
        save_image(np.asarray(volume, order=order), path)
        np.testing.assert_array_equal(np.fromfile(path, dtype="<u2").reshape(volume.shape), volume)
    with pytest.raises(ValueError, match="holds no shape"):
        load_image(path)
    with pytest.warns(UserWarning, match="fractions were dropped"):
        save_image(np.array([1.5]), path)
    for value in (-1, 65536, np.nan, np.inf):
        with pytest.raises(ValueError, match=r"\[0, 65535\]"):
            save_image(np.array([value]), path)
