# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""Image and volume loading/saving utilities for CubicalRipser workflows.

The helpers in this module are extracted from and compatible with the legacy
`demo/dipha2npy.py` and `demo/img2npy.py` scripts, but exposed as reusable
Python APIs.
"""

from __future__ import annotations

from pathlib import Path
import copy
import glob
import re
import struct
from typing import Any, Sequence, Union
import warnings

import numpy as np

from .transform import _require_rescale

PathLike = Union[str, Path]

_DIPHA_MAGIC = 8067171840
_DIPHA_COMPLEX_TYPE = 1
_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif"}
_FORMAT_BY_EXT = {
    ".npy": "numpy", ".npz": "numpy", ".complex": "dipha", ".txt": "perseus",
    ".dcm": "dicom", ".nrrd": "nrrd",
    **dict.fromkeys(_IMAGE_EXTENSIONS | {".pgm", ".raw", ".csv"}, "image"),
}


def _require_pil():
    try:
        from PIL import Image  # type: ignore
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("Pillow is required for image file loading/saving.") from exc
    return Image


def _require_nrrd():
    try:
        import nrrd  # type: ignore
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("pynrrd is required for .nrrd files. Install via `pip install pynrrd`.") from exc
    return nrrd


def _require_pydicom():
    try:
        import pydicom  # type: ignore
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("pydicom is required for DICOM files. Install via `pip install pydicom`.") from exc
    return pydicom


def _numeric_sort_key(name: str) -> tuple[tuple[int, ...], str]:
    return tuple(int(number) for number in re.findall(r"[0-9]+", name)), name


def _perseus_expected_size(shape: Sequence[int]) -> int:
    size = 1
    for length in shape:
        if length < 0:
            raise ValueError(f"PERSEUS axis lengths must be nonnegative, got {length}.")
        size *= length
    return size


def load_dipha_complex(path: PathLike, *, transpose_to_numpy: bool = True) -> np.ndarray:
    """Load a DIPHA `.complex` file into a NumPy array.

    The file stores the values with axis 0 varying fastest, as the CLI reads
    them. With ``transpose_to_numpy=False``, the values are instead read in
    NumPy's C order, with the last axis fastest.
    """
    data = Path(path).read_bytes()
    magic, data_type, size, dimensions = struct.unpack_from("qqqq", data, 0)
    if magic != _DIPHA_MAGIC:
        raise ValueError(f"Invalid DIPHA magic number in {path}: {magic}")
    if data_type != _DIPHA_COMPLEX_TYPE:
        raise ValueError(f"Unsupported DIPHA data type in {path}: {data_type}")

    offset = 8 * 4
    shape = struct.unpack_from("q" * dimensions, data, offset)
    values = np.frombuffer(data, dtype=np.float64, count=size, offset=offset + 8 * dimensions)
    return np.ascontiguousarray(values.reshape(shape, order="F" if transpose_to_numpy else "C"))


def save_dipha_complex(
    arr: np.ndarray | Sequence[Any],
    path: PathLike,
    *,
    transpose_for_dipha: bool = True,
) -> None:
    """Save an array as DIPHA `.complex`.

    The values are written with axis 0 varying fastest, as the CLI and
    :func:`load_dipha_complex` read them. With ``transpose_for_dipha=False``,
    they are written in NumPy's C order instead.
    """
    data = np.asarray(arr, dtype=np.float64)
    shape = data.shape
    size = int(np.prod(shape))
    dimensions = len(shape)

    with Path(path).open("wb") as f:
        f.write(struct.pack("qqqq", _DIPHA_MAGIC, _DIPHA_COMPLEX_TYPE, size, dimensions))
        f.write(struct.pack("q" * dimensions, *shape))
        f.write(data.tobytes(order="F" if transpose_for_dipha else "C"))


def load_perseus(path: PathLike, *, replace_minus_one_with: float = 0.0) -> np.ndarray:
    """Load a PERSEUS text file into a NumPy array."""
    with Path(path).open("r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    if not lines:
        raise ValueError("Invalid PERSEUS format: insufficient header lines.")

    dim = int(lines[0])
    if dim < 1 or dim > 4:
        raise ValueError(f"PERSEUS dimension must be 1-4, got {dim}.")

    data_start = dim + 1
    if len(lines) < data_start:
        raise ValueError(f"Incomplete PERSEUS header: expected {dim} axis lengths, got {len(lines) - 1}.")

    header_shape = [int(length) for length in lines[1:data_start]]
    expected_size = _perseus_expected_size(header_shape)
    value_count = len(lines) - data_start
    if value_count < expected_size:
        raise ValueError(f"Incomplete PERSEUS data: expected {expected_size} values, got {value_count}.")

    values: list[float] = []
    for line in lines[data_start : data_start + expected_size]:
        val = float(line)
        values.append(replace_minus_one_with if val == -1.0 else val)

    return np.array(values, dtype=np.float64).reshape(tuple(header_shape), order="F")


def save_perseus(arr: np.ndarray | Sequence[Any], path: PathLike) -> None:
    """Save an array to PERSEUS text format."""
    data = np.asarray(arr)
    if data.ndim < 1 or data.ndim > 4:
        raise ValueError("PERSEUS format supports arrays with dimension 1-4.")

    with Path(path).open("w", encoding="utf-8") as f:
        f.write(f"{data.ndim}\n")
        for size in data.shape:
            f.write(f"{int(size)}\n")
        for value in data.reshape(-1, order="F"):
            f.write(f"{float(value)}\n")


def _load_npz(path: PathLike, *, key: str | None = None) -> np.ndarray:
    z = np.load(path)
    if key is None:
        key = z.files[0]
    return np.asarray(z[key])


def _rescale_dicom_pixels(arr: np.ndarray, transform: Any) -> None:
    slope = float(transform.get("RescaleSlope", 1))
    intercept = float(transform.get("RescaleIntercept", 0))
    if slope != 1:
        arr *= slope
    if intercept != 0:
        arr += intercept


def _read_dicom(path: PathLike) -> Any:
    pydicom = _require_pydicom()
    ds = pydicom.dcmread(str(path), force=True)
    if not ds.file_meta.get("TransferSyntaxUID"):
        # Raw datasets can omit file meta. The dataset encoding identifies a
        # native syntax, but it cannot identify an encapsulated pixel codec.
        if "PixelData" in ds and ds["PixelData"].is_undefined_length:
            raise ValueError("Encapsulated DICOM pixel data requires a TransferSyntaxUID.")
        if ds.is_implicit_VR:
            syntax = pydicom.uid.ImplicitVRLittleEndian
        elif ds.is_little_endian:
            syntax = pydicom.uid.ExplicitVRLittleEndian
        else:
            syntax = pydicom.uid.ExplicitVRBigEndian
        ds.file_meta.TransferSyntaxUID = syntax

    return ds


def _load_dicom(path: PathLike, *, force_spacing: float | None = None) -> tuple[np.ndarray, Any]:
    ds = _read_dicom(path)
    pixels = ds.pixel_array
    if ds.get("ModalityLUTSequence"):
        try:
            from pydicom.pixels import apply_modality_lut
        except ImportError:  # pydicom 2.x
            from pydicom.pixel_data_handlers.util import apply_modality_lut
        arr = np.asarray(apply_modality_lut(pixels, ds), dtype=np.float64)
    else:
        arr = pixels.astype(np.float64)
        shared = ds.get("SharedFunctionalGroupsSequence")
        transform = shared[0].get("PixelValueTransformationSequence") if shared else None
        default_transform = transform[0] if transform else ds
        groups = ds.get("PerFrameFunctionalGroupsSequence")
        if groups:
            frames = arr[np.newaxis] if int(ds.get("NumberOfFrames", 1)) == 1 else arr
            if len(groups) != len(frames):
                raise ValueError("DICOM functional group count does not match the number of frames.")
            for frame, group in zip(frames, groups):
                transform = group.get("PixelValueTransformationSequence")
                _rescale_dicom_pixels(frame, transform[0] if transform else default_transform)
        else:
            _rescale_dicom_pixels(arr, default_transform)

    if force_spacing is not None and hasattr(ds, "PixelSpacing"):
        rescale = _require_rescale()
        row_scale, col_scale = (float(s) / float(force_spacing) for s in ds.PixelSpacing)
        scaling = [row_scale, col_scale]
        if int(ds.get("NumberOfFrames", 1)) > 1:
            scaling.insert(0, 1.0)
        if int(ds.SamplesPerPixel) > 1:
            scaling.append(1.0)
        arr = rescale(arr, scaling, mode="reflect", preserve_range=True)

    return arr, ds


def _read_pixels(img: Any) -> np.ndarray:
    # Modes with one channel of more than 8 bits keep their values: Pillow
    # clips them to 0-255 when converting to "L".
    if img.mode in ("I", "F") or img.mode.startswith("I;16"):
        arr = np.asarray(img)
        if img.mode == "I" and img.format == "PNG":  # 16 bits, widened by older versions of Pillow
            return arr.astype(np.uint16)
        return arr.astype(arr.dtype.newbyteorder("="), copy=False)
    return np.asarray(img.convert("L"))


def _load_pil_image(path: Path) -> np.ndarray:
    Image = _require_pil()
    with Image.open(path) as img:
        if img.format != "TIFF" or getattr(img, "n_frames", 1) == 1:
            return _read_pixels(img)
        pages = []
        layouts = set()
        for page in range(img.n_frames):
            img.seek(page)
            if img.tag_v2.get(254, 0) & 1:  # NewSubfileType: a reduced copy of another page
                continue
            pages.append(page)
            layouts.add((img.size, img.mode))
        if len(layouts) != 1:
            warnings.warn(f"The pages of {path} differ in size or pixel type; only the first is read.",
                          stacklevel=3)
            pages = [0]
        img.seek(pages[0])
        first = _read_pixels(img)
        if len(pages) == 1:
            return first
        volume = np.empty((len(pages), *first.shape), dtype=first.dtype)
        for values, page in zip(volume, pages):
            img.seek(page)
            values[...] = _read_pixels(img)
        return volume


def load_image(
    path: PathLike,
    *,
    force_spacing: float | None = None,
    npz_key: str | None = None,
    return_metadata: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Load one file into a NumPy array.

    Supported input formats include:
    `.npy`, `.npz`, `.complex` (DIPHA), `.txt` (PERSEUS), image files,
    `.dcm`, and `.nrrd`.

    Grayscale images of 16-bit integers, 32-bit integers or floats keep their
    values and type; other images are converted to 8-bit grayscale. The pages
    of a multi-page TIFF are stacked along axis 0.
    """
    p = Path(path)
    ext = p.suffix.lower()
    metadata: dict[str, Any] = {}

    if ext == ".npy":
        arr = np.load(p)
    elif ext == ".npz":
        arr = _load_npz(p, key=npz_key)
    elif ext == ".complex":
        arr = load_dipha_complex(p)
    elif ext == ".txt":
        arr = load_perseus(p)
    elif ext == ".csv":
        arr = np.loadtxt(p, delimiter=",")
    elif ext == ".nrrd":
        nrrd = _require_nrrd()
        arr, header = nrrd.read(str(p), index_order="C")
        metadata["nrrd_header"] = header
    elif ext == ".dcm":
        arr, ds = _load_dicom(p, force_spacing=force_spacing)
        metadata["dicom_dataset"] = ds
    elif ext == ".raw":
        raise ValueError(
            f"{p} holds no shape. Read it with np.fromfile(path, dtype='<u2').reshape(shape)."
        )
    else:
        arr = _load_pil_image(p)

    if return_metadata:
        return np.asarray(arr), metadata
    return np.asarray(arr)


def _in_numeric_order(files: list[Path]) -> list[Path]:
    # The file system lists them in no particular order.
    return sorted(files, key=lambda path: [_numeric_sort_key(part) for part in path.parts])


def _expand_series_inputs(inputs: PathLike | Sequence[PathLike]) -> list[Path]:
    if isinstance(inputs, (str, Path)):
        p = Path(inputs)
        if p.is_dir():
            return _in_numeric_order([x for x in p.iterdir() if x.is_file()])
        # A file can have the characters of a pattern in its name.
        if any(c in str(inputs) for c in "*?[") and not p.exists():
            return _in_numeric_order([Path(p) for p in glob.glob(str(inputs))])
        return [p]

    files: list[Path] = []
    for item in inputs:
        files.extend(_expand_series_inputs(item))
    return files


def load_series(
    inputs: PathLike | Sequence[PathLike],
    *,
    input_extension: str | None = None,
    sort: bool = False,
    numeric_sort: bool = False,
    force_spacing: float | None = None,
    squeeze: bool = True,
    return_metadata: bool = False,
) -> np.ndarray | tuple[np.ndarray, list[dict[str, Any]]]:
    """Load a series of files and stack them along the first axis.

    The files of a directory or a glob pattern are taken in the order of the
    numbers in their names (``x1_2``, ``x1_10``, ``x2_1``), and those of a list
    in the order given. ``numeric_sort=True`` sorts any input, also a list, by
    the numbers in the file names, and ``sort=True`` by the file names,
    character by character. Both ignore the names of the directories.
    """
    files = _expand_series_inputs(inputs)
    if input_extension is not None:
        ext = input_extension if input_extension.startswith(".") else f".{input_extension}"
        ext = ext.lower()
        files = [f for f in files if f.suffix.lower() == ext]
    if not files:
        raise ValueError("No input files found.")

    if numeric_sort:
        files.sort(key=lambda x: _numeric_sort_key(x.name))
    elif sort:
        files.sort(key=lambda x: x.name)

    arrays: list[np.ndarray] = []
    metas: list[dict[str, Any]] = []
    for path in files:
        loaded = load_image(
            path,
            force_spacing=force_spacing,
            return_metadata=return_metadata,
        )
        if return_metadata:
            assert isinstance(loaded, tuple)
            arr, meta = loaded
            arrays.append(arr)
            metas.append(meta)
        else:
            assert isinstance(loaded, np.ndarray)
            arrays.append(loaded)

    out = np.stack(arrays, axis=0)
    if squeeze:
        out = np.squeeze(out)

    if return_metadata:
        return out, metas
    return out


def _to_pixels(arr: np.ndarray, ext: str) -> tuple[np.ndarray, bool]:
    """Pixels to write for ``arr``, and whether they hold its values."""
    if arr.dtype == np.uint8:
        return arr, True
    if arr.dtype == np.bool_:
        return arr.astype(np.uint8) * 255, True
    if arr.dtype.kind == "u" and arr.dtype.itemsize == 2 and ext in {".png", ".tif", ".tiff"}:
        return arr.astype(np.uint16, copy=False), True
    with np.errstate(invalid="ignore"):  # NaN
        # NumPy scalars, since int8 cannot hold a plain 255 in some versions.
        pixels = np.clip(arr, np.uint8(0), np.uint8(255)).astype(np.uint8)
    return pixels, np.array_equal(pixels, arr)


def _save_pil_image(arr: np.ndarray, p: Path) -> None:
    Image = _require_pil()
    ext = p.suffix.lower()
    if arr.ndim == 2:
        slices = [(arr, p)]
    else:
        out_dir = p.with_suffix("")
        out_dir.mkdir(parents=True, exist_ok=True)
        slices = [(values, out_dir / f"{i:04d}{ext}") for i, values in enumerate(arr)]
    exact = True
    for values, destination in slices:
        pixels, same = _to_pixels(values, ext)
        exact &= same
        Image.fromarray(pixels).save(str(destination))
    if not exact:
        warnings.warn(
            f"{p} holds 8-bit pixels: values were clipped to [0, 255] and their fractions dropped. "
            "Scale the array first, or save it as .npy, or as uint16 to .png or .tif.",
            stacklevel=3,
        )


def _save_raw(arr: np.ndarray, p: Path) -> None:
    # Compared as Python numbers: 65535 is infinite as a float16.  False for NaN.
    if arr.size and not (arr.min().item() >= 0 and arr.max().item() <= 65535):
        raise ValueError(".raw output requires values in [0, 65535].")
    pixels = arr.astype("<u2")
    if not np.array_equal(pixels, arr):
        warnings.warn(f"{p} holds 16-bit integers: fractions were dropped.", stacklevel=3)
    pixels.tofile(str(p))


def _resolve_dicom_reference(dicom_reference: PathLike | Any | None) -> Any:
    if dicom_reference is None:
        raise ValueError(
            "Saving DICOM requires `dicom_reference` (path or loaded pydicom dataset)."
        )
    if isinstance(dicom_reference, (str, Path)):
        return _read_dicom(dicom_reference)
    return dicom_reference


def _save_dicom(arr: np.ndarray, path: PathLike, *, dicom_reference: PathLike | Any | None) -> None:
    ref = _resolve_dicom_reference(dicom_reference)
    if int(ref.get("NumberOfFrames", 1)) != 1 or int(ref.get("SamplesPerPixel", 1)) != 1:
        raise ValueError("Saving DICOM requires a single-frame grayscale reference.")
    if "FloatPixelData" in ref or "DoubleFloatPixelData" in ref or ref.BitsAllocated == 1:
        raise ValueError("Saving DICOM requires a reference with byte-aligned integer PixelData.")
    if any(ref.get(key) for key in (
        "ModalityLUTSequence", "SharedFunctionalGroupsSequence", "PerFrameFunctionalGroupsSequence",
    )):
        raise ValueError("Saving DICOM requires a reference with a single linear intensity scale.")
    slope = float(ref.get("RescaleSlope", 1))
    intercept = float(ref.get("RescaleIntercept", 0))
    if slope == 0 or not np.isfinite(slope) or not np.isfinite(intercept):
        raise ValueError("DICOM output requires a finite, nonzero slope and a finite intercept.")
    if ref.file_meta.TransferSyntaxUID.is_compressed:
        ref = copy.deepcopy(ref)
        ref.decompress()
    pydicom = _require_pydicom()
    if int(pydicom.__version_info__[0]) >= 3:
        from pydicom.pixels.utils import pixel_dtype as dicom_pixel_dtype
        write_options = {"enforce_file_format": True}
    else:  # pydicom 2.x
        from pydicom.pixel_data_handlers.util import pixel_dtype as dicom_pixel_dtype
        write_options = {"write_like_original": False}
    pixel_dtype = dicom_pixel_dtype(ref)

    def stored_values(values: np.ndarray) -> np.ndarray:
        if slope == 1 and intercept == 0 and values.dtype.kind in "biu":
            return values  # Preserve exact integer values, including 64-bit pixels.
        stored = np.subtract(values, intercept, dtype=np.float64)
        if slope != 1:
            stored /= slope
        return np.rint(stored, out=stored)

    if arr.ndim not in (2, 3) or not arr.size:
        raise ValueError("DICOM saving expects a nonempty 2D image or 3D series.")
    bits = int(ref.BitsStored)
    if not 1 <= bits <= pixel_dtype.itemsize * 8:
        raise ValueError("DICOM BitsStored is outside the reference pixel dtype.")
    minimum = -(1 << (bits - 1)) if int(ref.PixelRepresentation) else 0
    maximum = minimum + (1 << bits) - 1
    # Linear rescaling followed by rounding is monotone. Check both endpoints
    # before writing the first slice, retaining only one slice of work space.
    endpoints = stored_values(np.array([arr.min(), arr.max()]))
    if not all(minimum <= value <= maximum for value in endpoints.tolist()):
        raise ValueError(f"DICOM stored pixel values must be finite and in [{minimum}, {maximum}].")

    series_uid = pydicom.uid.generate_uid()

    def write_slice(values: np.ndarray, destination: Path, instance_number: int) -> None:
        ds = copy.deepcopy(ref)
        ds.SeriesInstanceUID = series_uid
        ds.SOPInstanceUID = pydicom.uid.generate_uid()
        ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
        ds.InstanceNumber = instance_number
        ds.PixelData = stored_values(values).astype(pixel_dtype, copy=False).tobytes()
        ds.Rows, ds.Columns = values.shape
        ds.save_as(str(destination), **write_options)

    p = Path(path)
    if arr.ndim == 3:
        out_dir = p.with_suffix("")
        out_dir.mkdir(parents=True, exist_ok=True)
        for i, values in enumerate(arr):
            write_slice(values, out_dir / f"{i:04d}.dcm", i + 1)
    else:
        write_slice(arr, p, 1)


def save_image(
    arr: np.ndarray | Sequence[Any],
    path: PathLike,
    *,
    dicom_reference: PathLike | Any | None = None,
) -> None:
    """Save an array to a file.

    Supported output formats include:
    `.npy`, `.npz`, `.complex`, `.txt` (PERSEUS), image files, `.dcm`, `.nrrd`,
    and `.raw` (uint16 little-endian, without the shape; values outside
    [0, 65535] raise ``ValueError``).

    Image files hold 8-bit pixels: values are clipped to [0, 255] and their
    fractions dropped, with a warning if this changes any. ``uint16`` arrays
    are written to `.png` and `.tif` with 16 bits, and boolean ones as 0 and
    255. A 3D array is written as numbered slices in a directory.
    """
    data = np.asarray(arr)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ext = p.suffix.lower()

    if ext == ".npy":
        np.save(p, data)
    elif ext == ".npz":
        np.savez_compressed(p, data=data)
    elif ext == ".complex":
        save_dipha_complex(data, p)
    elif ext == ".txt":
        save_perseus(data, p)
    elif ext == ".nrrd":
        nrrd = _require_nrrd()
        nrrd.write(str(p), data, index_order="C")
    elif ext == ".dcm":
        _save_dicom(data, p, dicom_reference=dicom_reference)
    elif ext == ".raw":
        _save_raw(data, p)
    elif ext in _IMAGE_EXTENSIONS or ext == ".pgm":
        if data.ndim not in (2, 3):
            raise ValueError("Image saving expects a 2D image or 3D series.")
        _save_pil_image(data, p)
    else:
        raise ValueError(f"Unsupported output format: {ext}")


def detect_format(path: PathLike) -> str:
    """Return a logical format label from extension."""
    return _FORMAT_BY_EXT.get(Path(path).suffix.lower(), "unknown")


__all__ = [
    "detect_format",
    "load_dipha_complex",
    "save_dipha_complex",
    "load_perseus",
    "save_perseus",
    "load_image",
    "load_series",
    "save_image",
]
