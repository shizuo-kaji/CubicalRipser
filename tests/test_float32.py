"""Float32 is promoted on the existing grid copy. Compare to explicit widening."""

import numpy as np
import pytest

import cripser


@pytest.mark.parametrize("filtration", ["V", "T"])
@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("shape, kwargs", [
    ((21,), {}),
    ((17, 11), {"periodic": (False, True), "coeff": 3}),
    ((7, 9), {"threshold": np.nextafter(1., 2.)}),
    ((4, 1, 3), {"embedded": True}),
    ((5, 6, 7), {"representatives": True}),
    ((4, 5, 3), {"top_dim": True, "embedded": True}),
    ((3, 4, 2, 5), {"periodic": True, "top_dim": True}),
    ((4, 3, 5, 4), {"coeff": 3, "critical": False}),
])
def test_float32_matches_widening(filtration, order, shape, kwargs):
    a = np.array(np.random.default_rng(3).integers(-4, 6, shape), dtype=np.float32, order=order)
    a.flat[:4] = [0.1, -0., 0., np.nextafter(np.float32(1), np.float32(2))]
    a.setflags(write=False)
    expected = cripser.compute_ph(a.astype(np.float64), filtration=filtration, n_threads=1, **kwargs)
    actual = cripser.compute_ph(a, filtration=filtration, n_threads=2, **kwargs)
    if kwargs.get("representatives"):
        expected, ref = expected
        actual, cycles = actual
        assert len(cycles) == len(ref)
        for c, r in zip(cycles, ref):
            np.testing.assert_array_equal(c, r)
    assert actual.dtype == expected.dtype == np.float64
    assert actual.shape == expected.shape
    assert actual.tobytes() == expected.tobytes()


def test_float32_views_and_byte_order():
    a = np.arange(35, dtype=np.float32).reshape(7, 5)
    unaligned = np.ndarray(a.shape, np.float32, buffer=bytearray(a.nbytes + 1), offset=1)
    unaligned[...] = a
    for view in [a[::-1, ::2], a.astype(a.dtype.newbyteorder()), unaligned]:
        np.testing.assert_array_equal(cripser.compute_ph(view), cripser.compute_ph(view.astype(np.float64)))


@pytest.mark.parametrize("function", [cripser.computePH, cripser.computePH_T])
def test_implicit_integer_conversion_keeps_precision(function):
    arr = np.array([2**24 + 1, 2**24 + 3, 2**24 + 2], dtype=np.int64)
    np.testing.assert_array_equal(function(arr), function(arr.astype(np.float64)))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_unaligned_input_is_copied_by_high_level_only(dtype):
    data = np.arange(12, dtype=dtype).reshape(4, 3)
    a = np.ndarray(data.shape, dtype, buffer=bytearray(data.nbytes + 1), offset=1)
    a[...] = data
    assert not a.flags.aligned
    for filt, raw in [("V", cripser.computePH), ("T", cripser.computePH_T)]:
        with pytest.raises(ValueError, match="aligned"):
            raw(a)
        np.testing.assert_array_equal(cripser.compute_ph(a, filtration=filt),
                                      cripser.compute_ph(data, filtration=filt))
