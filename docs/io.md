# Input and output

[Manual](README.md) · Previous: [CLI](cli.md) · Next: [Constructions](concepts.md)

## CLI input formats

| Extension | Interpretation |
| --- | --- |
| `.npy` | 1D–4D NumPy array of native-endian `float64` values in C or Fortran order. |
| `.csv` | Rectangular 2D numeric grid, with no header. The CLI maps columns to `x` and rows to `y`. |
| `.txt` | Perseus-style dimension and shape header followed by scalar values. |
| `.complex` | DIPHA image/cubical-complex binary. |

The C++ CLI accepts these extensions in either case. It rejects NaN
values with exit status 1. The diagnostic gives the array index for
NumPy, CSV and DIPHA input. In a Perseus `.txt` file the parser can stop
at the NaN token and report "fewer values than the header states".
See [missing values](concepts.md#missing-values).

For consistent coordinates between Python and the CLI, prefer `.npy`.
The Python API accepts [additional dtypes](python-api.md#input-shape-and-memory-layout).
Convert integer images and float32 arrays before saving for the native CLI.

```python
import numpy as np

image = np.arange(20, dtype=np.uint16).reshape(4, 5)
np.save("input.npy", np.asarray(image, dtype=np.float64))
```

For **CSV input**, the native CLI indexes pixels as (column, row).
Python's `load_image` and `np.loadtxt` use (row, column). For example,
to reproduce the native CLI's coordinates in Python, transpose the
input grid before computing persistence. The `ndmin` argument keeps a
single row or column two-dimensional. To check all nine columns,
save the following two rows as `asymmetric.csv`.

```csv
0,3,5
4,1,6
```

```bash
./build/cubicalripser --output coordinates.csv asymmetric.csv
```

```python
import numpy as np
import cripser

grid = np.loadtxt("asymmetric.csv", delimiter=",", ndmin=2).T
ph = cripser.compute_ph(grid, inf_cutoff=False)
np.testing.assert_array_equal(ph, np.loadtxt("coordinates.csv", delimiter=",", ndmin=2))
```

The component born at 1 merges at 3. Its destroyer is at (1, 0),
the second column of the first row. Each row of `coordinates.csv` is
an interval.
See [CLI output files](cli.md#output-files) for persistence-table formats.

## Perseus and DIPHA

Perseus text starts with the number of dimensions, then one axis length per
line, then one value per line with the first axis varying fastest (Fortran
order). Helpers are `cripser.load_perseus` and `cripser.save_perseus`.
The Python reader raises `ValueError` if an axis length is missing or
negative, or if the file ends before the declared number of values.

**Perseus reserves `-1`.** The CLI replaces it with its filtration threshold
before any embedding. Python's `load_perseus` replaces it with 0 by default.
For an ordinary sublevel filtration, `replace_minus_one_with=np.inf` keeps
these entries out of the filtration. Use `.npy` when `-1` is an ordinary
filtration value or when exact round trips are required.

DIPHA `.complex` files store the axis lengths and then the values with the
first axis varying fastest, as the CLI reads them. `cripser.load_dipha_complex`
and `cripser.save_dipha_complex` (used by `load_image` and `save_image`)
preserve the axis order. The options `transpose_to_numpy=False` and
`transpose_for_dipha=False` read and write values in C order instead.

See the [Perseus](https://people.maths.ox.ac.uk/nanda/perseus/) and
[DIPHA](https://github.com/DIPHA/dipha#file-formats) format references.

## Images and slice stacks

`load_image` reads `.npy`, `.npz`, `.csv`, Perseus `.txt`, DIPHA `.complex`,
DICOM `.dcm`, NRRD `.nrrd`, and ordinary images. For a NumPy archive, use
`load_image("maps.npz", npz_key="image")` to select an array. The default
is the first array. Grayscale images of 16-bit integers, 32-bit integers
or floats keep their values and type. Other images are converted to 8-bit
grayscale. Multi-page TIFFs are stacked along axis 0. If the pages differ
in size or pixel type, the loader warns and returns the first page.
For an animated GIF, it reads the first frame. Install
[format-specific dependencies](installation.md#optional-dependencies).

```python
import cripser

image = cripser.load_image("image.png")
ph = cripser.compute_ph(image, maxdim=1)
```

DICOM input is decoded using the file's transfer syntax. RLE Lossless works
with pydicom and NumPy. JPEG and JPEG 2000 may require an additional decoder.
The returned `float64` values include the modality LUT or the rescale
transformation (stored value × slope + intercept). For enhanced multi-frame
images, the loader applies the shared or per-frame pixel value transformation.
VOI windowing is a display operation and is omitted. Encapsulated pixel data
requires a transfer syntax UID in the file metadata.
[pydicom decoder support](https://pydicom.github.io/pydicom/stable/guides/user/image_data_handlers.html)

For DICOM output, `save_image(..., dicom_reference=...)` takes a single-frame
grayscale reference with byte-aligned integer pixels. It inverts the top-level
slope and intercept and rounds to the nearest stored integer (ties to even).
Nonfinite values or rounded values outside the signed or unsigned
`BitsStored` range raise `ValueError` before any slice is written. With a
compressed reference, the output uses uncompressed pixel data. Each call
creates a new series in the reference study and assigns a unique SOP Instance
UID to each output image. For a 3D array the slices inherit the reference
image's spatial metadata, including its position. Applications that need
patient-space coordinates must supply the actual geometry for each slice.

To assemble a volume from a series of slices, use `load_series`.

```python
import cripser

volume = cripser.load_series(
    "slices/", input_extension="png", numeric_sort=True, squeeze=False,
)
ph = cripser.compute_ph(volume, maxdim=2)
```

`load_series` stacks along axis 0. The files of a directory or a glob pattern
are ordered by the numbers in their names, compared one by one (`x1_2`,
`x1_10`, `x2_1`). A list keeps its order, unless `numeric_sort=True` orders it
by the numbers in its file names. `sort=True` instead sorts by file name,
character by character (`x1_10` before `x1_2`). Both ignore the names of the
folders, so they can mix the files of a pattern such as `scan*/*.png`.
With both flags off, these files come folder by folder. For DICOM data,
ensure that the filenames or an explicitly ordered file list match the
intended slice order. The loader does not infer it from anatomical metadata.
The default `squeeze=True` removes singleton axes. Disable it to preserve them.

`load_image(..., return_metadata=True)` returns `(array, metadata)`.
`load_series` can similarly return per-file metadata. `save_image` dispatches
by output extension. Specialized helpers are available for Perseus and DIPHA.
`cripser.detect_format(path)` tells the format that an extension stands for.

For ordinary 8-bit images, `save_image` clips values to [0, 255], drops
their fractions, and warns if this changes any. Scale the array first, use
`.npy`, or convert it to `uint16`, which `.png` and `.tif` store with 16 bits.
Boolean arrays are written as 0 and 255. `.raw` output holds 16-bit
little-endian integers without the shape. Values outside [0, 65535] raise
`ValueError`. Read it with `np.fromfile(path, dtype="<u2").reshape(shape)`.

## Preprocessing

`binarize`, `apply_transform`, and `preprocess_image` expose the demo pipeline
as library functions. See `cripser.SUPPORTED_TRANSFORMS` for the accepted
names. With both thresholds set, the foreground mask is
`(image >= threshold) & (image <= threshold_upper_limit)`.
Omitting one bound leaves that side unrestricted. Omitting both selects
an Otsu threshold.

```python
import numpy as np
import cripser

image = np.array([[0., 0., 0.], [0., 1., 0.], [0., 0., 0.]])
field = cripser.preprocess_image(
    image, transform="distance", threshold=0.5, dtype="float64",
)
ph = cripser.compute_ph(field, maxdim=1)
```

For height, radial and geodesic transforms, the default background can
enter the filtration at the same value as the last foreground pixels.
For example, a ring under `"downward"` may close and fill at the same
step, leaving no positive-length H₁ interval. Use `background=np.inf` to
keep the background outside the ordinary sublevel filtration. This option
applies only to those three families of transforms.

Preprocessing changes the filtration whose topology you measure. `preprocess_image`
applies transpose, slice range, rescaling, tiling, transform, value shift, and
dtype conversion in that order. The [PH helper](cli.md#python-helper-script)
applies its transform before rescaling. Distance transforms need SciPy,
automatic thresholding and rescaling need scikit-image, and geodesic
transforms need scikit-fmm.

## Conversion script

[`demo/img2npy.py`](../demo/img2npy.py) converts images and arrays without
computing persistence. Run it from a source checkout. Use `--dtype float64`
for NumPy input to the native CLI.

```bash
python demo/img2npy.py -h
python demo/img2npy.py image.jpg output.npy --dtype float64
python demo/img2npy.py "input*.jpg" volume.npy --sort --dtype float64
python demo/img2npy.py input00.dcm input01.dcm input02.dcm volume.npy
python demo/img2npy.py "dicom/*.dcm" output.npy
python demo/img2npy.py img.npy img.complex
python demo/img2npy.py img.complex img.npy
python demo/img2npy.py result.output result.npy
```

The last form reads DIPHA persistence output (`.output` or `.diagram`) into
a three-column array of dimensions, births and deaths. Quote glob patterns
to let `load_series` expand and order them consistently across shells.
