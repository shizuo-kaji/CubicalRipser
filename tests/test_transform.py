# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
import numpy as np
import pytest

import cripser
from cripser.transform import binarize, apply_transform, preprocess_image


def test_binarize_with_threshold_range():
    arr = np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64)
    out = binarize(arr, threshold=0.5, threshold_upper_limit=1.0)
    np.testing.assert_array_equal(out, np.array([False, True, True, False]))


def test_apply_upward_and_radial_transform():
    out = apply_transform(np.array([[0.0, 1, 1], [1, 1, 0]]), "upward", threshold=0.5)
    np.testing.assert_array_equal(out, [[0, 0, 0], [-1, -1, 0]])
    out = apply_transform(np.array([[1.0, 1], [1, 0]]), "radial", threshold=0.5, origin=(0, 0))
    np.testing.assert_allclose(out, [[0, 1], [1, np.sqrt(2)]])


def test_apply_distance_transform():
    pytest.importorskip("scipy")
    # The distance to the nearest voxel below the threshold.
    out = apply_transform(np.pad(np.ones((3, 3)), 1), "distance", threshold=0.5)
    np.testing.assert_array_equal(out[1:4, 1:4], [[1, 1, 1], [1, 2, 1], [1, 1, 1]])
    assert out.sum() == 10


def test_preprocess_image_pipeline_without_optional_deps():
    arr = np.arange(6).reshape(2, 3)
    out = preprocess_image(
        arr,
        transpose=(1, 0),
        zrange=(0, 2),
        tile=2,
        shift_value=5,
        dtype=np.int32,
    )
    expected = np.array(
        [
            [5, 8, 5, 8],
            [6, 9, 6, 9],
            [5, 8, 5, 8],
            [6, 9, 6, 9],
        ],
        dtype=np.int32,
    )
    np.testing.assert_array_equal(out, expected)


def test_geodesic_distance_with_and_without_mask():
    pytest.importorskip("skfmm")
    for masked in (False, True):
        field = np.ones((3, 3))
        field[-1, -1] = not masked
        for transform, sign in (("geodesic", 1), ("geodesic_inv", -1)):
            out = apply_transform(field, transform, threshold=0.5)
            np.testing.assert_allclose(out[0], np.array([0., 1., 2.]) * sign)
            assert np.isfinite(out).all()
            assert not masked or out[-1, -1] == out.max()


RING = np.pad(np.pad(np.zeros((3, 3)), 1, constant_values=1.0), 1)


def test_background_out_of_the_filtration_keeps_every_loop():
    for transform in ("upward", "downward", "radial", "radial_inv"):
        default = apply_transform(RING, transform, threshold=0.5)
        out = apply_transform(RING, transform, threshold=0.5, background=np.inf)
        np.testing.assert_array_equal(out[RING > 0], default[RING > 0])
        assert (out[RING == 0] == np.inf).all()
        ph = cripser.compute_ph(out, maxdim=1)
        assert np.count_nonzero(ph[:, 0] == 1) == 1
        np.testing.assert_array_equal(
            preprocess_image(RING, transform=transform, threshold=0.5, background=np.inf), out)
        assert (apply_transform(RING, transform, threshold=0.5, background=-3)[RING == 0] == -3).all()
    # The default can hide the loop.
    ph = cripser.compute_ph(apply_transform(RING, "downward", threshold=0.5), maxdim=1)
    assert not (ph[:, 0] == 1).any()
    for transform in ("distance", "signed_distance_inv", "binarisation"):
        with pytest.raises(ValueError, match="background"):
            apply_transform(RING, transform, threshold=0.5, background=0.0)


def test_background_of_a_geodesic_transform():
    pytest.importorskip("skfmm")
    default = apply_transform(RING, "geodesic", threshold=0.5, origin=(1, 1))
    out = apply_transform(RING, "geodesic", threshold=0.5, origin=(1, 1), background=np.inf)
    np.testing.assert_array_equal(out[RING > 0], default[RING > 0])
    assert (out[RING == 0] == np.inf).all()
