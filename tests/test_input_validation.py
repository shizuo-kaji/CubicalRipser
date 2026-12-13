"""Regression tests for input shapes that used to crash or return wrong values."""

import re

import numpy as np
import pytest

import cripser
from cripser import datasets


# An axis longer than 2^15 overflowed the 15-bit coordinate packing in Cube:
# (40000, 2, 2) segfaulted, and (34000, 2, 2) silently reported a clamped
# coordinate (33000 came back as 32767) instead of failing.
@pytest.mark.parametrize(
    "shape, kwargs",
    [
        ((40000, 2, 2), {"maxdim": 2}),
        ((34000, 2, 2), {"maxdim": 2}),
        ((40000, 3), {"maxdim": 1, "top_dim": True}),
        ((40000, 3), {"maxdim": 1, "representatives": True}),
    ],
)
def test_oversized_axis_is_rejected(compute_ph_raw, shape, kwargs):
    arr = np.zeros(shape)
    with pytest.raises(ValueError, match="exceeds the maximum"):
        compute_ph_raw(arr, **kwargs)


# The same sizes must keep working on the planar fast path, which uses its own
# wider packing -- a long 1D time series is a documented use case.
@pytest.mark.parametrize("shape, maxdim", [((200000,), 0), ((40000, 3), 1)])
def test_large_planar_inputs_still_supported(compute_ph_raw, shape, maxdim):
    arr = np.random.default_rng(0).random(shape)
    ph = compute_ph_raw(arr, maxdim=maxdim)
    assert ph.shape[0] > 0


@pytest.mark.parametrize("shape", [(0, 5), (5, 0), (0,), (3, 0, 2)])
def test_empty_axis_is_rejected(compute_ph_raw, shape):
    with pytest.raises(ValueError, match="length 0"):
        compute_ph_raw(np.zeros(shape))


# A single voxel has no edges, so the essential H0 birth was never initialised
# and came back as DBL_MAX instead of the voxel's own value.
@pytest.mark.parametrize("shape", [(1, 1), (1, 1, 1), (1, 1, 1, 1)])
def test_single_cell_birth_is_the_cell_value(shape):
    ph = cripser.compute_ph(np.full(shape, 3.0))
    assert ph.shape[0] == 1
    assert ph[0, 1] == 3.0
    assert not np.isfinite(ph[0, 2])


# top_dim computes the top dimension alone.  It used to crash the process (T),
# return an empty table (4D) and, for the V-construction, return pairs that
# differ from the ordinary computation.
@pytest.mark.parametrize("filtration", ["V", "T"])
@pytest.mark.parametrize("embedded", [False, True])
@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize(
    "shape", [(9, 10), (2, 6), (5, 6, 7), (4, 3, 5, 4), (7, 1), (6, 1, 7)]
)
def test_top_dim_matches_ordinary_computation(filtration, embedded, ties, shape):
    rng = np.random.default_rng(2)
    arr = rng.integers(0, 3, shape).astype(np.float64) if ties else rng.random(shape)
    d = arr.ndim
    top = cripser.compute_ph(arr, filtration=filtration, embedded=embedded, top_dim=True)
    full = cripser.compute_ph(arr, filtration=filtration, embedded=embedded, maxdim=d - 1)
    full = full[full[:, 0] == d - 1]
    assert np.all(top[:, 0] == d - 1)
    assert sorted(map(tuple, top[:, 1:3])) == sorted(map(tuple, full[:, 1:3]))

    # Creator and destroyer values; a creator outside the input is -1.
    k = 4 if d == 4 else 3
    sign = -1.0 if embedded else 1.0
    creator = top[:, 3 : 3 + d].astype(np.int64)
    destroyer = top[:, 3 + k : 3 + k + d].astype(np.int64)
    inside = np.all(creator >= 0, axis=1)
    assert np.all(creator[~inside] == -1)
    np.testing.assert_array_equal(sign * arr[tuple(creator[inside].T)], top[inside, 1])
    np.testing.assert_array_equal(sign * arr[tuple(destroyer.T)], top[:, 2])


def test_top_dim_of_1d_input_is_the_ordinary_computation():
    arr = np.random.default_rng(1).random(50)
    np.testing.assert_array_equal(
        cripser.compute_ph(arr, top_dim=True), cripser.compute_ph(arr)
    )


# maxdim was narrowed to 8 bits before being bounded by the input's
# dimensions, so maxdim=256 computed H0 alone and a negative maxdim everything.
@pytest.mark.parametrize("shape", [(9, 10), (5, 6, 7)])
def test_maxdim_beyond_the_dimensions(compute_ph_raw, shape):
    arr = np.random.default_rng(3).random(shape)
    full = compute_ph_raw(arr, maxdim=len(shape) - 1)
    for maxdim in (len(shape), 256, 2**31 - 1):
        np.testing.assert_array_equal(compute_ph_raw(arr, maxdim=maxdim), full)
    with pytest.raises(ValueError, match="maxdim must not be negative"):
        compute_ph_raw(arr, maxdim=-1)


# nanobind takes an array as C- or Fortran-contiguous whatever the stride of
# an axis of length 1, so the order must not be read from such an axis: a
# one-channel image moved to the front (stride 1 there, C order) was read as
# Fortran order, and a Fortran array with a new first axis (stride 0 there) as
# C order, with permuted or wrong pairs and no error.
def _moved_channel(a):
    # An image with a channel axis of its own (stride 1 element), moved to
    # the front as torch's permute(2, 0, 1) does.
    image = np.empty(a.shape + (1,))
    image[..., 0] = a
    return np.moveaxis(image, -1, 0)


LAYOUT_VIEWS = {
    "moved_channel": _moved_channel,
    "fortran_new_axis": lambda a: np.asfortranarray(a)[None],
    "fortran_expand_dims": lambda a: np.expand_dims(np.asfortranarray(a), 0),
    "fortran_inner_axis": lambda a: np.asfortranarray(a)[:, None],
    "c_last_axis": lambda a: a[..., None],
}


@pytest.mark.parametrize("view", sorted(LAYOUT_VIEWS))
@pytest.mark.parametrize("shape", [(5, 6), (6, 6), (4, 3, 5)])
def test_views_with_an_axis_of_length_one(compute_ph_raw, view, shape):
    arr = LAYOUT_VIEWS[view](datasets.uniform_noise(shape, seed=8))
    assert arr.flags.c_contiguous or arr.flags.f_contiguous
    copy = np.array(arr, order="C", copy=True)
    np.testing.assert_array_equal(compute_ph_raw(arr), compute_ph_raw(copy))
    filtration = "V" if compute_ph_raw is cripser.computePH else "T"
    np.testing.assert_array_equal(cripser.compute_ph(arr, filtration=filtration),
                                  cripser.compute_ph(copy, filtration=filtration))


@pytest.mark.parametrize("view", sorted(LAYOUT_VIEWS))
def test_nan_index_in_a_view_with_an_axis_of_length_one(compute_ph_raw, view):
    arr = LAYOUT_VIEWS[view](np.zeros((4, 3, 5)))
    index = tuple(min(i, n - 1) for i, n in zip((0, 2, 1, 3), arr.shape))
    arr[index] = np.nan
    with pytest.raises(ValueError, match=re.escape(f"input value at index {index} is NaN")):
        compute_ph_raw(arr, maxdim=0)


# A NaN value has no place in the filtration.  It used to give wrong pairs on
# every path (intervals ending before they begin, classes missing), and the
# 3D/4D reduction could run without end while its memory grew.  H_0 alone is
# computed by union-find, which ends even with NaN, so these tests cannot run
# away if the check is lost.
NAN_SHAPES = [(7,), (5, 6), (4, 5, 3), (3, 4, 2, 3)]
NAN_OPTIONS = [{}, {"embedded": True}, {"top_dim": True}, {"periodic": True},
               {"top_dim": True, "embedded": True}, {"representatives": True},
               {"threshold": 0.5}, {"n_threads": 0}]


@pytest.mark.parametrize("shape", NAN_SHAPES)
@pytest.mark.parametrize("options", NAN_OPTIONS)
@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize("where", [0, -1])
def test_nan_is_rejected(compute_ph_raw, shape, options, order, sign, where):
    arr = np.asarray(np.random.default_rng(3).random(shape), order=order)
    arr.flat[where] = np.copysign(np.nan, sign)  # NaN from 0/0 has its sign bit set
    index = tuple(int(i) for i in np.unravel_index(where % arr.size, shape))
    with pytest.raises(ValueError, match=re.escape(f"input value at index {index} is NaN")):
        compute_ph_raw(arr, maxdim=0, **options)


def test_nan_is_rejected_by_the_python_functions():
    arr = np.zeros((3, 4, 5))
    arr[1, 2, 3] = np.nan
    for filtration in ("V", "T"):
        with pytest.raises(ValueError, match=re.escape("input value at index (1, 2, 3) is NaN")):
            cripser.compute_ph(arr, filtration=filtration, maxdim=0)
    torch = pytest.importorskip("torch")
    with pytest.raises(ValueError, match=re.escape("input value at index (1, 2, 3) is NaN")):
        cripser.compute_ph_torch(torch.tensor(arr), maxdim=0)


@pytest.mark.parametrize("filtration", ["V", "T"])
@pytest.mark.parametrize("options", [[], ["--embedded"], ["--top_dim"], ["--periodic"],
                                     ["--critical", "--threads", "0"]])
@pytest.mark.parametrize("shape", [(5, 6), (4, 5, 3), (3, 4, 2, 3)])
def test_nan_is_rejected_by_the_cli(run_cli_process, filtration, options, shape):
    arr = np.random.default_rng(4).random(shape)
    arr.flat[arr.size // 2] = np.nan
    result = run_cli_process(arr, filtration, "--maxdim", "0", *options)
    assert result.returncode == 1
    assert " is NaN, which has no place in a filtration" in result.stderr


# Two inputs whose 3D reduction took memory until the process failed (T) or
# never finished (V) before NaN was rejected.  maxdim 0 keeps them bounded
# should the check be lost.
@pytest.mark.parametrize("filtration, shape, seed, step, periodic, threshold", [
    ("T", (3, 4, 2), 0, 4, [False, False, True], 0.66),
    ("V", (3, 2, 4), 1, 3, [True, True, False], 0.0),
])
def test_nan_input_that_ran_away_is_rejected(filtration, shape, seed, step, periodic, threshold):
    arr = datasets.uniform_noise(shape, seed=seed)
    arr.flat[::step] = np.nan
    with pytest.raises(ValueError, match=re.escape("input value at index (0, 0, 0) is NaN")):
        cripser.compute_ph(arr, filtration=filtration, maxdim=0, embedded=True,
                           periodic=periodic, threshold=threshold)


# Values to leave out of the filtration, such as missing ones, can be given
# inf (-inf with embedded=True, which negates the values): a value at or above
# the threshold never enters, and top_dim's duality holds for them.
@pytest.mark.parametrize("filtration", ["V", "T"])
@pytest.mark.parametrize("embedded", [False, True])
@pytest.mark.parametrize("shape", [(9, 10), (5, 6, 7), (4, 3, 5, 4)])
def test_values_left_out_as_infinite(filtration, embedded, shape):
    arr = datasets.uniform_noise(shape, seed=5)
    arr[datasets.uniform_noise(shape, seed=6) < 0.2] = np.nan
    filled = np.where(np.isnan(arr), -np.inf if embedded else np.inf, arr)
    d = arr.ndim
    full = cripser.compute_ph(filled, filtration=filtration, embedded=embedded, maxdim=d - 1)
    assert np.all(np.isfinite(full[:, 1]))
    top = cripser.compute_ph(filled, filtration=filtration, embedded=embedded, top_dim=True)
    full = full[full[:, 0] == d - 1]
    assert sorted(map(tuple, top[:, :3])) == sorted(map(tuple, full[:, :3]))
