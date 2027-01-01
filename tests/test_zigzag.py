# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
from collections import Counter
from itertools import groupby, product
import os
import subprocess
import sys

import numpy as np
import pytest

import cripser
from test_coeff import _cable
from zigzag_reference import explicit_fzz_zigzag, explicit_fzz_zigzag_rows, spacetime_cone_zigzag


MODES = [dict(filtration=f, connect=c) for f in ("V", "T") for c in ("intersection", "union")]
EACH_MODE = pytest.mark.parametrize("mode", MODES, ids=lambda m: "-".join(m.values()))


def barcode(masks, **kwargs):
    """Counter of (dim, 2*birth, 2*death) from compute_zigzag."""
    out = cripser.compute_zigzag(masks, **kwargs)
    assert out.shape[1] == 9
    return Counter(
        (int(r[0]), int(round(2 * r[1])), int(round(2 * r[2]))) for r in out
    )


def random_masks(rng, frames, shape, density=None):
    if density is None:
        density = rng.uniform(0.3, 0.9)
    return rng.random((frames,) + tuple(shape)) < density


def ring(n=5):
    r = np.zeros((n, n), dtype=bool)
    r[1:-1, 1:-1] = True
    r[n // 2, n // 2] = False
    return r


def cable(q):
    """Values 0 on a closed curve winding q times along a solid torus, 1 on
    the rest of the solid torus and 2 around it (see test_coeff._cable).  The
    loop of the curve is q times that of the solid torus, so the inclusion is
    an isomorphism of H_1 over F_p unless p divides q, when it is zero."""
    return _cable(q, n=16, radius=5.0, tube=2.0)


def growing_barcode(first, frames, connect="intersection", **kwargs):
    """The zigzag barcode of the masks ``first <= t``, t = 0..frames-1, from
    the sublevel persistence of ``first``."""
    ph = cripser.compute_ph(first.astype(np.float64), maxdim=first.ndim - 1, **kwargs)
    expected = Counter()
    for k, b, d in ph[:, :3]:
        if b >= frames or d == b:
            continue
        last = frames - 1 if d >= frames else d - 1  # last frame alive
        if connect == "intersection":
            key = (int(k), int(2 * b), int(2 * last + 1 if d < frames else 2 * last))
        else:
            key = (int(k), int(max(2 * b - 1, 0)), int(2 * last))
        expected[key] += 1
    return expected


def test_location_and_ends_of_an_interval():
    masks = np.zeros((4, 5, 5), dtype=bool)
    masks[1:3, 2, 3] = True
    np.testing.assert_array_equal(cripser.compute_zigzag(masks), [[0, 1.0, 2.0, 2, 3, 0, 2, 3, 0]])
    assert barcode(masks, connect="union") == Counter({(0, 1, 5): 1})
    # A class that is alive in the last frame has no destroyer.
    np.testing.assert_array_equal(cripser.compute_zigzag(masks[:3]), [[0, 1.0, 2.0, 2, 3, 0, -1, -1, -1]])
    for mode in MODES:
        out = cripser.compute_zigzag(np.stack([ring()] * 3), **mode)
        assert out[:, :3].tolist() == [[0, 0, 2], [1, 0, 2]] and np.all(out[:, 6:9] == -1)


def test_intervals_between_and_within_frames():
    # Both frames are connected, but their intersection is two bars.
    u = np.zeros((4, 3), dtype=bool)
    u[:, 0] = u[:, 2] = True
    cap = u.copy()
    u[3, :] = True
    cap[0, :] = True
    assert barcode(np.stack([u, cap])) == Counter({(0, 0, 2): 1, (0, 1, 1): 1})
    closed = ring()
    opened = closed.copy()
    opened[1, 2] = False
    assert barcode(np.stack([opened, closed, opened])) == Counter({(0, 0, 4): 1, (1, 2, 2): 1})


def test_t_construction_connects_diagonal_voxels():
    masks = np.zeros((1, 2, 2), dtype=bool)
    masks[0, 0, 0] = masks[0, 1, 1] = True
    assert barcode(masks, filtration="V") == Counter({(0, 0, 0): 2})
    assert barcode(masks, filtration="T") == Counter({(0, 0, 0): 1})


def test_matches_spacetime_cone_reference():
    rng = np.random.default_rng(0)
    for _ in range(240):
        frames = int(rng.integers(1, 6))
        shape = rng.integers(2, 6, size=int(rng.integers(1, 3)))
        masks = random_masks(rng, frames, shape)
        assert barcode(masks) == spacetime_cone_zigzag(masks)


@EACH_MODE
def test_matches_explicit_fastzigzag_reference(mode):
    rng = np.random.default_rng(7)
    for shape, cases, coeffs in [
        ((4,), 30, (2,)), ((7,), 4, (3, 5)), ((4, 3), 30, (2,)), ((5, 5), 8, (3, 5)), ((3, 2, 3), 6, (2,)),
        # Denser masks with more frames, so that H_1 and H_2 intervals of all
        # endpoint types occur.
        ((7, 7), 8, (2,)), ((4, 4, 4), 4, (2,)), ((4, 4, 4), 8, (3, 5)), ((5, 4, 5), 4, (3, 5)),
    ]:
        dense = np.prod(shape) > 20
        for _ in range(cases):
            frames = int(rng.integers(3, 6) if dense else rng.integers(1, 5))
            masks = random_masks(rng, frames, shape, rng.uniform(0.5, 0.85) if dense else None)
            for coeff in coeffs:
                expected = explicit_fzz_zigzag(masks, *mode.values(), coeff=coeff)
                assert barcode(masks, coeff=coeff, **mode) == expected, (shape, coeff)


@EACH_MODE
def test_growing_masks_match_sublevel_persistence(mode):
    rng = np.random.default_rng(11)
    for shape, frames in product(((9,), (7, 6), (4, 5, 4)), (1, 5)):
        first = rng.integers(0, frames + 1, size=shape)  # frames = never
        masks = np.stack([first <= t for t in range(frames)])
        assert barcode(masks, **mode) == growing_barcode(first, frames, **mode)


def test_memory_layout_and_dtype_do_not_change_result():
    masks = random_masks(np.random.default_rng(9), 4, (6, 5, 3), density=0.6)
    strided = np.repeat(masks, 2, axis=2)[:, :, ::2]
    assert not (strided.flags.c_contiguous or strided.flags.f_contiguous)
    noncanon_c = np.where(masks, np.uint8(2), np.uint8(0)).view(np.bool_)
    noncanon_f = np.asfortranarray(np.where(masks, np.uint8(128), np.uint8(0))).view(np.bool_)
    for filtration in ("V", "T"):
        expected = cripser.compute_zigzag(masks, filtration=filtration)
        for variant in (np.asfortranarray(masks), masks.astype(np.uint8),
                        np.asfortranarray(masks.astype(np.int32)), strided,
                        noncanon_c, noncanon_f):
            np.testing.assert_array_equal(cripser.compute_zigzag(variant, filtration=filtration), expected)


@EACH_MODE
def test_exhaustive_and_maxdim(mode):
    rng = np.random.default_rng(17)
    for shape in ((30,), (8, 8), (7, 9), (4, 4, 4), (5, 5, 4)):
        masks = random_masks(rng, 6, shape, rng.uniform(0.4, 0.8))
        full = cripser.compute_zigzag(masks, **mode)
        np.testing.assert_array_equal(cripser.compute_zigzag(masks, exhaustive=False, **mode), full)
        for maxdim in range(len(shape)):
            np.testing.assert_array_equal(
                cripser.compute_zigzag(masks, maxdim=maxdim, **mode), full[full[:, 0] <= maxdim])


@EACH_MODE
def test_coeff_winding_loop_splits_when_p_divides_the_winding(mode):
    # H_1 is F_p at every position, and the inclusion of the curve in the
    # solid torus is multiplication by q.  The connecting complex of two
    # different frames is the curve (intersection) or the solid torus (union).
    wide = [True, False, True, False, False, True]  # the solid torus, or the curve
    join = min if mode["connect"] == "intersection" else max
    positions = [wide[0]]
    for a, b in zip(wide, wide[1:]):
        positions += [join(a, b), b]
    last = len(positions) - 1
    split, start = [], 0  # one interval for each stretch of the same complex
    for _, group in groupby(positions):
        end = start + len(list(group))
        split.append((start, end - 1))
        start = end
    for q in (2, 3):
        arr = cable(q)
        masks = np.stack([arr <= 1 if w else arr <= 0 for w in wide])
        growing = np.stack([arr <= t for t in range(3)])
        for p in (2, 3, 5):
            expected = Counter({(0, 0, last): 1})
            expected.update((1, b, d) for b, d in ([(0, last)] if q % p else split))
            assert barcode(masks, coeff=p, **mode) == expected
            assert barcode(growing, coeff=p, **mode) == growing_barcode(arr, 3, coeff=p, **mode)


@EACH_MODE
def test_only_dimension_1_of_three_spatial_axes_depends_on_coeff(mode):
    rng = np.random.default_rng(23)
    for shape in ((40,), (14, 15)):
        masks = random_masks(rng, 6, shape, 0.6)
        np.testing.assert_array_equal(
            cripser.compute_zigzag(masks, coeff=7, **mode), cripser.compute_zigzag(masks, **mode))
    # The cable next to, and apart from, a block of noise.
    arr = cable(2)
    frames = np.stack([arr <= 1, arr <= 0, arr <= 1, arr <= 0])
    gap = np.zeros((4, 16, 16, 3), dtype=bool)
    masks = np.concatenate([frames, gap, random_masks(rng, 4, (16, 16, 12), 0.75)], axis=3)
    f2 = cripser.compute_zigzag(masks, **mode)
    f3 = cripser.compute_zigzag(masks, coeff=3, **mode)
    assert sorted(map(tuple, f2[f2[:, 0] == 1][:, 1:3])) != sorted(map(tuple, f3[f3[:, 0] == 1][:, 1:3]))
    for dim in (0, 2):  # with the same locations and order
        assert np.count_nonzero(f2[:, 0] == dim) > 1
        np.testing.assert_array_equal(f2[f2[:, 0] == dim], f3[f3[:, 0] == dim])
    # Without H_2, the reduction that finds H_1 is the first one. H_0 alone is computed over F_2.
    for maxdim in (1, 0):
        np.testing.assert_array_equal(
            cripser.compute_zigzag(masks, coeff=3, maxdim=maxdim, **mode), f3[f3[:, 0] <= maxdim])


def test_coeff_large_prime():
    arr = cable(3)
    masks = np.stack([arr <= 1, arr <= 0, arr <= 2, arr <= 0, arr <= 1])
    small = cripser.compute_zigzag(masks, coeff=46337)
    large = cripser.compute_zigzag(masks, coeff=2**31 - 1)
    np.testing.assert_array_equal(large, small)
    assert barcode(masks, coeff=3) != barcode(masks, coeff=2**31 - 1)


def test_empty_frames():
    assert cripser.compute_zigzag(np.zeros((3, 4, 4), dtype=bool)).shape == (0, 9)
    masks = np.zeros((3, 4, 4), dtype=bool)
    masks[1, 1:3, 1:3] = True
    assert barcode(masks) == Counter({(0, 2, 2): 1})


@EACH_MODE
def test_multi_word_frame_boundaries_and_maxdim_zero(mode):
    rng = np.random.default_rng(31)
    for frames, shape in ((63, (6, 5)), (64, (6, 5)), (65, (6, 5)), (130, (5, 4)), (66, (4, 3, 3))):
        masks = random_masks(rng, frames, shape, 0.55)
        # Force a cell run spanning across the 64-frame word boundary too.
        if frames >= 66:
            masks[58:66, 0] = True
        full = cripser.compute_zigzag(masks, **mode)
        h0 = cripser.compute_zigzag(masks, maxdim=0, **mode)
        np.testing.assert_array_equal(h0, full[full[:, 0] == 0])
        if len(shape) == 2 and frames <= 65:
            assert barcode(masks, **mode) == explicit_fzz_zigzag(masks, *mode.values())


@EACH_MODE
def test_explicit_reference_full_rows_and_ladder(mode):
    rng = np.random.default_rng(41)
    for shape, coeff in (((4, 3), 2), ((3, 3, 3), 2), ((3, 3, 3), 3)):
        masks = random_masks(rng, 4, shape, 0.6)
        np.testing.assert_array_equal(
            cripser.compute_zigzag(masks, coeff=coeff, **mode),
            explicit_fzz_zigzag_rows(masks, *mode.values(), coeff=coeff),
        )
    # Two-frame ladder exercising negative-edge MSF path contraction.
    ladder = np.ones((2, 129, 3), dtype=bool)
    ladder[0, :-1, 1] = False
    ladder[1, 1::2, 1] = False
    got = cripser.compute_zigzag(ladder, **mode)
    np.testing.assert_array_equal(cripser.compute_zigzag(ladder, maxdim=0, **mode), got[got[:, 0] == 0])


def test_streaming_builder_and_thread_determinism():
    # Exceed the 16,384-frame streaming threshold with a small mask embedded at
    # the origin and noncanonical true bytes, comparing against a tiny padded grid.
    rng = np.random.default_rng(52)
    patch = rng.random((4, 5, 5)) < 0.6
    small = np.zeros((16400, 7, 7), dtype=np.uint8)
    small[:4, :5, :5] = np.where(patch, np.uint8(2), np.uint8(0))
    small[4:, 0, 0] = 2
    tiny = np.zeros((8, 7, 7), dtype=bool)
    tiny[:4, :5, :5] = patch
    tiny[4:, 0, 0] = True
    for filt in ("V", "T"):
        got_stream = cripser.compute_zigzag(small.view(np.bool_), filtration=filt)
        got_fast = cripser.compute_zigzag(tiny, filtration=filt)
        assert got_stream.shape == got_fast.shape
        # Deaths at the end of observation map to T - 1 with -1 destroyers.
        expected = got_fast.copy()
        expected[expected[:, 2] == 7.0, 2] = 16399.0
        np.testing.assert_array_equal(got_stream, expected)

    # Compare CRIPSER_NUM_THREADS=1 vs 3 vs default across multi-block 2D and 3D inputs.
    code = (
        "import hashlib, numpy as np, cripser\n"
        "rng = np.random.default_rng(61)\n"
        "a = cripser.compute_zigzag(rng.random((20, 96, 96)) < 0.5)\n"
        "b = cripser.compute_zigzag(rng.random((10, 20, 18, 16)) < 0.5, coeff=3)\n"
        "h = hashlib.sha256(a.tobytes() + b.tobytes()).hexdigest()\n"
        "print(h)\n"
    )
    digests = []
    for nt in ("1", "3", None):
        env = os.environ.copy()
        if nt is None:
            env.pop("CRIPSER_NUM_THREADS", None)
        else:
            env["CRIPSER_NUM_THREADS"] = nt
        out = subprocess.check_output([sys.executable, "-c", code], env=env, text=True)
        digests.append(out.strip())
    assert digests[0] == digests[1] == digests[2]


def test_input_validation():
    masks = np.zeros((2, 3), dtype=bool)
    for given, options, error, message in [
        (np.zeros((3, 3, 3)), {}, TypeError, None), (masks[0], {}, ValueError, None),
        (np.zeros((2, 2, 2, 2, 2), dtype=bool), {}, ValueError, None),
        (np.zeros((2, 0, 3), dtype=bool), {}, ValueError, None),
        (masks, {"filtration": "X"}, ValueError, None), (masks, {"connect": "both"}, ValueError, None),
        (masks, {"maxdim": -1}, ValueError, None),
        (masks, {"coeff": 3.0}, TypeError, None),  # as compute_ph, it takes no float
        *((masks, {"coeff": c}, ValueError, "prime below 2\\^31") for c in (0, 1, 4, 9, -3, 2**31)),
    ]:
        with pytest.raises(error, match=message):
            cripser.compute_zigzag(given, **options)
