# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""Check the public C ABI against compute_ph, including row order and locations."""

import ctypes as ct
import os
from pathlib import Path
import sys

import numpy as np
import pytest

import cripser


INVALID_ARGUMENT, ABI_MISMATCH, RANGE_ERROR = 1, 2, 3
NO_LOCATIONS = 64


class Options(ct.Structure):
    _fields_ = [
        ("abi_version", ct.c_uint32), ("maxdim", ct.c_int32),
        ("threshold", ct.c_double), ("coeff", ct.c_int32),
        ("n_threads", ct.c_int32), ("periodic", ct.c_uint32), ("flags", ct.c_uint32),
    ]


class Result(ct.Structure):
    _fields_ = [
        ("data", ct.POINTER(ct.c_double)), ("rows", ct.c_size_t),
        ("columns", ct.c_size_t), ("error", ct.c_char * 256),
    ]


def _library_path():
    if "CRIPSER_C_API_LIB" in os.environ:
        return Path(os.environ["CRIPSER_C_API_LIB"]).resolve(strict=True)
    root = Path(__file__).resolve().parents[1]
    dirs = [root / "build", root / "build-native"]
    if "CRIPSER_CLI_DIR" in os.environ:
        dirs = [Path(os.environ["CRIPSER_CLI_DIR"])]
    names = ("libcripser.dylib",) if sys.platform == "darwin" else ("libcripser.so",)
    if os.name == "nt":
        names = ("cripser.dll", "libcripser.dll")
    for directory in dirs:
        for path in (directory, directory / "Release"):
            for name in names:
                if (path / name).is_file():
                    return (path / name).resolve()
    pytest.skip("C API shared library not built (set CRIPSER_C_API_LIB to specify one)")


@pytest.fixture(scope="module", params=[ct.c_double, ct.c_float], ids=["float64", "float32"])
def c_api(request, check_current):
    path = _library_path()
    check_current(path)
    lib = ct.CDLL(str(path))
    lib.cripser_abi_version.argtypes = []
    lib.cripser_abi_version.restype = ct.c_uint32
    assert lib.cripser_abi_version() == 1
    lib.cripser_options_init.argtypes = [ct.POINTER(Options)]
    lib.cripser_options_init.restype = None
    lib.scalar = request.param
    lib.compute = lib.cripser_compute_ph_f32 if lib.scalar is ct.c_float else lib.cripser_compute_ph
    lib.compute.argtypes = [
        ct.POINTER(lib.scalar), ct.c_size_t, ct.POINTER(ct.c_size_t), ct.c_size_t,
        ct.POINTER(Options), ct.POINTER(Result),
    ]
    lib.compute.restype = ct.c_int
    lib.cripser_free_result.argtypes = [ct.POINTER(Result)]
    lib.cripser_free_result.restype = None
    return lib


def _options(order="C", filtration="V", embedded=False, top_dim=False, critical=True,
             inf_cutoff=True, periodic=(), maxdim=3, threshold=sys.float_info.max,
             coeff=2, n_threads=0):
    flags = ((1 if order == "F" else 0) | (2 if filtration == "T" else 0)
             | (4 if embedded else 0) | (8 if top_dim else 0)
             | (0 if critical else 16) | (0 if inf_cutoff else 32))
    mask = sum(1 << axis for axis, wrap in enumerate(periodic) if wrap)
    return Options(1, maxdim, threshold, coeff, n_threads, mask, flags)


def _compute(c_api, arr, options, out):
    assert arr.dtype == c_api.scalar
    return c_api.compute(
        arr.ctypes.data_as(ct.POINTER(c_api.scalar)), arr.size,
        arr.ctypes.shape_as(ct.c_size_t), arr.ndim, options, out,
    )


def _compare(c_api, arr, options, **kwargs):
    expected = cripser.compute_ph(arr.astype(np.float64, copy=False), **kwargs)
    if options and options.flags & NO_LOCATIONS:
        expected = expected[:, :3]
    out = Result()
    try:
        status = _compute(c_api, arr, options, out)
        assert status == 0 and not out.error, out.error.decode()
        assert (out.rows, out.columns) == expected.shape
        assert bool(out.data) == bool(out.rows)
        if out.rows:
            assert ct.string_at(out.data, expected.nbytes) == expected.tobytes()
    finally:
        c_api.cripser_free_result(out)


def test_default_options(c_api):
    opts = Options()
    ct.memset(ct.byref(opts), 0xff, ct.sizeof(opts))
    c_api.cripser_options_init(opts)
    expected = _options()
    for field, _ in Options._fields_:
        assert getattr(opts, field) == getattr(expected, field)
    _compare(c_api, np.array([[0., 3., 5.], [4., 1., 6.]], dtype=c_api.scalar), None)


def test_c_api_pairs(c_api):
    for shape, kwargs in [
        ((13,), {}),
        ((6, 4), {"threshold": np.nextafter(1., 2.)}),  # keep double precision for float input
        ((5, 7), {"threshold": 1.5, "maxdim": 0}),
        ((8, 7), {"top_dim": True, "embedded": True}),
        ((1, 5, 4), {"embedded": True}),
        ((4, 3, 5), {"periodic": (True, False, True), "threshold": np.inf}),
        ((4, 3, 5, 2), {"critical": False, "n_threads": 1}),
        ((4, 5, 3, 6), {"top_dim": True}),
        ((3, 2, 4, 2), {"periodic": (True,) * 4, "maxdim": 4}),
        ((3, 1, 2, 4), {"threshold": -np.inf}),
    ]:
        for order in "CF":
            for filtration in "VT":
                arr = np.array(np.random.default_rng(7).integers(-3, 4, shape), dtype=c_api.scalar, order=order)
                if kwargs.get("top_dim"):
                    # Force a strict interior extremum for both constructions.
                    arr[tuple(n // 2 for n in shape)] = -4 if kwargs.get("embedded") else 4
                _compare(c_api, arr, _options(order, filtration, **kwargs), filtration=filtration, **kwargs)
                if kwargs.get("top_dim"):
                    # A shell that enters at -inf: the dual shortcut would miss its birth.
                    arr[...] = np.inf if kwargs.get("embedded") else -np.inf
                    arr[tuple(n // 2 for n in shape)] = 0.1
                    _compare(c_api, arr, _options(order, filtration, **kwargs), filtration=filtration, **kwargs)


def test_c_api_coeff(c_api):
    # H1 of this input differs over F2 and F3 (see test_coeff.py).
    arr = np.random.default_rng(22).random((20, 20, 20)).astype(c_api.scalar, copy=False)
    kwargs = dict(filtration="T", coeff=3, n_threads=2)
    _compare(c_api, arr, _options(**kwargs), **kwargs)


def test_c_api_no_locations(c_api):
    arr = np.asfortranarray(np.random.default_rng(7).random((3, 4, 5, 2)), dtype=c_api.scalar)
    for threshold in (np.inf, -np.inf):
        opts = _options("F", "T", threshold=threshold)
        opts.flags |= NO_LOCATIONS
        _compare(c_api, arr, opts, filtration="T", threshold=threshold)
    # Cross the 2^15-row parallel write_pair_rows grain with and without locations.
    big = np.random.default_rng(11).random((480, 480)).astype(c_api.scalar, copy=False)
    for no_loc in (False, True):
        opts = _options(n_threads=2)
        if no_loc:
            opts.flags |= NO_LOCATIONS
        _compare(c_api, big, opts, n_threads=2)


def test_c_api_deaths(c_api):
    # DBL_MAX / 2 reaches the Python cutoff, while FLT_MAX / 2 and
    # nextafter(DBL_MAX / 2, 0) stay finite.
    half = np.finfo(c_api.scalar).max / 2
    arr = np.array([-0., half, 1.], dtype=c_api.scalar)
    for inf_cutoff in (True, False):
        got = cripser.compute_ph(arr.astype(np.float64, copy=False), inf_cutoff=inf_cutoff)
        expected_finite_death = (np.inf if (inf_cutoff and c_api.scalar is ct.c_double)
                                 else float(half))
        assert sorted(got[:, 2].tolist()) == [expected_finite_death,
                                              np.inf if inf_cutoff else np.finfo(np.float64).max]
        opts = _options(inf_cutoff=inf_cutoff)
        _compare(c_api, arr, opts, inf_cutoff=inf_cutoff)
        opts.flags |= NO_LOCATIONS
        _compare(c_api, arr, opts, inf_cutoff=inf_cutoff)
    if c_api.scalar is ct.c_double:
        below = np.nextafter(np.finfo(np.float64).max / 2, 0.0)
        arr_below = np.array([0.0, below, 1.0], dtype=np.float64)
        got_below = cripser.compute_ph(arr_below, inf_cutoff=True)
        assert sorted(got_below[:, 2].tolist()) == [below, np.inf]
        _compare(c_api, arr_below, _options(inf_cutoff=True), inf_cutoff=True)


def test_c_api_invalid_arguments(c_api):
    values = (c_api.scalar * 2)(0., 1.)
    shape = (ct.c_size_t * 1)(2)
    assert c_api.compute(values, 2, shape, 1, None, None) == INVALID_ARGUMENT
    out = Result()
    bad_abi = Options(2, 3, np.inf, 2, 0, 0, 0)
    assert c_api.compute(values, 2, shape, 1, bad_abi, out) == ABI_MISMATCH
    assert out.error and not out.data
    for data, count, dims, rank, opts in [
        (None, 2, shape, 1, None),
        (values, 2, None, 1, None),
        (values, 1, shape, 1, None),
        (values, 2, shape, 0, None),
        (values, 2, (ct.c_size_t * 5)(2, 1, 1, 1, 1), 5, None),
        (values, 0, (ct.c_size_t * 1)(0), 1, None),
        (values, 2, shape, 1, Options(1, 3, np.inf, 2, 0, 0, 128)),
        (values, 2, shape, 1, _options(n_threads=-1)),
        (values, 2, shape, 1, _options(periodic=(False, True))),
    ]:
        out = Result()
        assert c_api.compute(data, count, dims, rank, opts, out) == INVALID_ARGUMENT
        assert out.error and not out.data
        c_api.cripser_free_result(out)
        assert not out.error


def test_c_api_shape_limits_before_reading_data(c_api):
    # Supply the real buffer length, so even a missing guard cannot trigger
    # a huge allocation. A representable shape fails with a count mismatch.
    values = (c_api.scalar * 1)(0)
    side = 1 << (ct.sizeof(ct.c_size_t) * 4 - 2)
    for shape, opts in [
        ((-1,), None),
        ((side * 2, side * 2), None),  # input bytes overflow size_t
        ((side, 2 * side - 1), _options(embedded=True)),  # framed planar grid overflows size_t
        ((2147483645,), _options(top_dim=True, embedded=True)),  # 1D top_dim > 2^31 - 2 vertices
        ((2147483644,), _options(filtration="T", top_dim=True, embedded=True)),
        ((46341, 46341), None),  # > 2^31 - 2 vertices
        ((46341, 46341), _options(top_dim=True)),
        ((46340, 46340), _options(filtration="T")),
        ((46340, 46340), _options(embedded=True)),
        ((46340, 46340), _options(top_dim=True, embedded=True)),
        ((32761, 2, 2), None),
        # 1290^3 fits in int32 but the sum of all four padded strides does not.
        ((2, 1288, 1288, 1288), None),
        ((2, 1286, 1286, 1286), _options(top_dim=True)),
        ((256,) * 4, _options(top_dim=True, periodic=(True,) * 4)),
    ]:
        out = Result()
        dims = (ct.c_size_t * len(shape))(*shape)
        assert c_api.compute(values, 1, dims, len(shape), opts, out) == RANGE_ERROR
        assert out.error and not out.data

    if ct.sizeof(ct.c_size_t) == 8:
        # One element shorter fits the vertex / stencil bound; only the
        # deliberately tiny buffer prevents computation.
        for shape, opts in [
            ((2147483644,), _options(top_dim=True, embedded=True)),
            ((46340, 46340), None),
            ((46340, 46340), _options(top_dim=True)),
            ((46338, 46338), _options(embedded=True)),
            ((2, 1287, 1287, 1287), None),
        ]:
            dims = (ct.c_size_t * len(shape))(*shape)
            out = Result()
            assert c_api.compute(values, 1, dims, len(shape), opts, out) == INVALID_ARGUMENT
            assert b"count" in out.error


def test_c_api_long_planar_axis(c_api):
    arr = np.zeros((32761, 2), dtype=c_api.scalar)
    _compare(c_api, arr, None)
    _compare(c_api, arr, _options(top_dim=True), top_dim=True)


def test_c_api_reports_core_errors(c_api):
    for kwargs in ({}, {"top_dim": True}, {"maxdim": -1}, {"coeff": 4}, {"threshold": np.nan}):
        for order in "CF":
            arr = np.zeros((2, 3), order=order, dtype=c_api.scalar)
            if not kwargs or kwargs.get("top_dim"):
                # The first NaN in memory order depends on the layout.
                arr[1, 0] = arr[0, 1] = np.nan
            with pytest.raises(ValueError) as error:
                cripser.compute_ph(arr, **kwargs)
            out = Result()
            assert _compute(c_api, arr, _options(order, **kwargs), out) == INVALID_ARGUMENT
            assert not out.data and out.error.decode() == str(error.value)
