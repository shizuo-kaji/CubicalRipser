# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""Persistence images and histogram volumes."""

import json

import numpy as np
import pytest

import cripser
from cripser import datasets, fit_persistence_image, vectorization
from cripser.vectorization import create_PH_histogram_volume, persistence_image
from helpers import KINDS, as_input


# ---- Persistence images ----

def _direct_image(table, dims, birth_range, life_range, sigma, bins, power):
    """The definition, one interval and one pixel at a time."""
    image = np.zeros((len(dims), bins[0], bins[1]))
    for dim, birth, death in np.asarray(table)[:, :3]:
        if dim in dims and np.isfinite([birth, death]).all():
            life = death - birth
            for i, y in enumerate(np.linspace(*life_range, bins[0])):
                for j, x in enumerate(np.linspace(*birth_range, bins[1])):
                    kernel = np.exp(-((birth - x) ** 2 + (life - y) ** 2) / (2 * sigma ** 2))
                    image[dims.index(dim), i, j] += life ** power * kernel
    return image


@KINDS
def test_persistence_image_follows_its_definition(kind, monkeypatch):
    monkeypatch.setattr(vectorization, "_PI_CHUNK", 7)  # several blocks
    table = cripser.compute_ph(datasets.gaussian_random_field((14, 15), sigma=1, seed=3), maxdim=1)
    options = dict(birth_range=(-2.0, 1.5), life_range=(0.1, 2.0), sigma=0.3)
    expected = _direct_image(table, (1, 0), bins=(5, 6), power=1.5, **options)
    options.update(homology_dims=(1, 0), n_life_bins=5, n_birth_bins=6, weight_power=1.5, dtype=np.float64)
    image = persistence_image(as_input(table, kind), **options)
    assert expected.min(axis=(1, 2)).max() > 0
    np.testing.assert_allclose(np.asarray(image), expected, rtol=1e-12)
    normalized = persistence_image(as_input(table, kind), normalize=True, **options)
    np.testing.assert_allclose(np.asarray(normalized), expected / expected.sum((1, 2), keepdims=True), rtol=1e-12)


TABLES = [
    [[0, -1.0, 3.0], [0, 0.5, 0.75], [1, 2.0, 2.5], [0, -1.0, np.inf], [2, -9.0, 9.0]],
    [[1, 0.0, 1.0], [0, -np.inf, 0.0], [2, 0.0, 50.0]],
    np.empty((0, 3)),
]


@KINDS
def test_fit_covers_every_finite_interval_of_the_dimensions(kind):
    tables = [as_input(table, kind) for table in TABLES]
    settings = fit_persistence_image(tables, homology_dims=(1, 0))
    assert settings == {"homology_dims": (1, 0), "birth_range": (-1.0, 2.0),
                        "life_range": (0.0, 4.0), "sigma": 0.5}
    assert fit_persistence_image(iter(tables), homology_dims=(1, 0)) == settings
    assert fit_persistence_image(tables)["homology_dims"] == (0, 1, 2)

    # The settings can be stored as JSON, and give images of one shape.
    loaded = json.loads(json.dumps(settings))
    for table in tables:
        image, metadata = persistence_image(table, return_metadata=True, **settings)
        assert image.shape == (2, 16, 16)
        assert metadata["lifetime_outside"] == 0.0
        assert np.array_equal(np.asarray(image), np.asarray(persistence_image(table, **loaded)))
    table = as_input([[0, 0.0, 1.0], [0, 0.0, 6.0], [0, 9.0, 10.0], [1, 0.0, 100.0]], kind)
    _, metadata = persistence_image(table, homology_dims=(0,), birth_range=(0, 1), life_range=(0, 2),
                                    return_metadata=True)
    assert metadata["lifetime_outside"] == 7 / 8


@KINDS
def test_default_settings_are_those_fitted_to_the_diagram(kind):
    table = as_input(cripser.compute_ph(
        datasets.gaussian_random_field((40, 40), sigma=2, seed=1), maxdim=1), kind)
    for dims in (None, (0,), (1,)):
        image, metadata = persistence_image(table, homology_dims=dims, return_metadata=True)
        settings = fit_persistence_image(table, homology_dims=dims)
        assert {key: metadata[key] for key in settings} == settings
        assert np.array_equal(np.asarray(image), np.asarray(persistence_image(table, **settings)))
    table = as_input([[0, 0.0, 1.0], [0, 0.5, 0.75], [0, 1.0, 2.5]], kind)
    _, metadata = persistence_image(table, quantile_range=(0.1, 0.9), return_metadata=True)
    np.testing.assert_allclose([metadata["birth_range"], metadata["life_range"]], [(0.1, 0.9), (0.4, 1.4)])


@KINDS
def test_default_ranges_of_small_diagrams(kind):
    for table, dims, birth_range, life_range in [
        ([[0, 0.0, 1.0], [0, 0.0, 1.0]], None, (-0.5, 0.5), (0.0, 1.0)),  # as in a binary image
        ([[0, 5.0, 9.0]], None, (3.0, 7.0), (0.0, 4.0)),
        ([[0, 5.0, 9.0], [0, 6.0, 7.0]], (1,), (5.0, 6.0), (0.0, 4.0)),  # no interval in H1
        ([[0, 2.0, 2.0], [0, 5.0, 5.0]], None, (2.0, 5.0), (0.0, 3.0)),  # no lifetime
        (cripser.compute_zigzag(np.ones((1, 4, 4), dtype=bool)), None, (-0.5, 0.5), (0.0, 1.0)),
    ]:
        table = np.asarray(table)
        image, metadata = persistence_image(as_input(table, kind), homology_dims=dims, return_metadata=True)
        assert (metadata["birth_range"], metadata["life_range"]) == (birth_range, life_range)
        assert bool((image > 0).all()) == (dims is None and (table[:, 2] > table[:, 1]).any())


@KINDS
def test_ranges_need_a_finite_interval(kind):
    essential = as_input([[0, 0.0, np.inf]], kind)
    for call in (lambda: persistence_image(essential), lambda: fit_persistence_image([essential]),
                 lambda: fit_persistence_image([]),
                 lambda: fit_persistence_image([as_input(TABLES[0], kind)], homology_dims=(3,))):
        with pytest.raises(ValueError, match="No finite PH pairs"):
            call()
    image, metadata = persistence_image(essential, birth_range=(0, 1), life_range=(0, 4), return_metadata=True)
    assert metadata["sigma"] == 0.5
    assert not image.any()
    with pytest.raises(ValueError, match="2D array"):  # a table given as rows
        fit_persistence_image([[0, 0.0, 1.0], [0, 0.5, 1.0]])


@KINDS
def test_raw_infinite_values_do_not_stretch_the_ranges(kind):
    field = datasets.gaussian_random_field((20, 20), sigma=2, seed=0)
    raw = cripser.computePH(field, maxdim=1)  # essential deaths at DBL_MAX
    assert raw[:, 2].max() > 1e308
    embedded = cripser.compute_ph(field, maxdim=1, embedded=True)  # births at -DBL_MAX
    assert embedded[:, 1].min() < -1e308
    for table in (raw, embedded):
        finite = table[(np.abs(table[:, 1]) < 1e300) & (np.abs(table[:, 2]) < 1e300)]
        expected = persistence_image(as_input(finite, kind))
        assert np.array_equal(np.asarray(persistence_image(as_input(table, kind))), np.asarray(expected))
        assert fit_persistence_image(as_input(table, kind)) == fit_persistence_image(finite)


def test_persistence_image_has_a_gradient():
    torch = pytest.importorskip("torch")
    table = np.array([[0, 0.2, 0.7], [0, 0.5, 0.9], [1, 0.1, 0.6], [1, 0.3, np.inf]])
    settings = fit_persistence_image(table)
    ph = torch.tensor(table, requires_grad=True)
    image = persistence_image(ph, **settings)
    with torch.no_grad():  # reuses its buffer
        assert torch.equal(persistence_image(ph, **settings), image)
    (image ** 2).sum().backward()
    assert torch.isfinite(ph.grad).all() and ph.grad[:3, 1:].any()
    empty = torch.tensor([[0, 0.5, 0.5]], requires_grad=True)
    persistence_image(empty, **settings).sum().backward()
    assert empty.grad[0, 2] > 0  # as if it began to grow, with every version of PyTorch

    pairs = torch.tensor(table[:3, 1:], requires_grad=True)
    dims = torch.tensor(table[:3, :1])

    def of_pairs(x):
        return persistence_image(torch.cat([dims, x], dim=1), n_life_bins=3, n_birth_bins=4, **settings)

    assert torch.autograd.gradcheck(of_pairs, pairs)
    assert torch.autograd.gradgradcheck(of_pairs, pairs)


def test_torch_image_keeps_its_precision():
    torch = pytest.importorskip("torch")
    table = cripser.compute_ph(datasets.uniform_noise((40, 40), seed=0), maxdim=1)[:, :3]
    ph = torch.tensor(table, dtype=torch.float32)
    settings = fit_persistence_image(table)
    reference = persistence_image(ph, **settings)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert torch.equal(persistence_image(ph, **settings), reference)
    half = persistence_image(ph, dtype=torch.float16, **settings)
    assert torch.equal(half, reference.to(torch.float16))
    # Values beyond the range of the type, squared.
    ph = torch.tensor([[0, -40000, 40000]] * 3, dtype=torch.float16)
    settings = dict(birth_range=(-50000, 50000), life_range=(0, 1e5), sigma=10000, normalize=True)
    image, metadata = persistence_image(ph, return_metadata=True, **settings)
    assert image.dtype == torch.float16 and metadata["lifetime_outside"] == 0
    np.testing.assert_allclose(image, persistence_image(ph.double().numpy(), **settings), atol=1e-3)
    assert fit_persistence_image([ph])["life_range"] == (0.0, 80000.0)
    assert torch.isfinite(persistence_image(ph, normalize=True)).all()


# ---- Histogram volumes ----

FIELD = datasets.gaussian_random_field((9, 14, 6), sigma=1, seed=2)


def _direct_volume(table, shape, birth_range, life_range, homology_dims=(0, 1, 2), n_life_bins=4, n_birth_bins=4,
                   location="birth", stride=1, weight_power=0, drop_nonfinite=True):
    """The definition, one interval at a time."""
    ndim, k = len(shape), (table.shape[1] - 3) // 2
    stride = np.broadcast_to(stride, ndim)
    location = [location] * len(homology_dims) if isinstance(location, str) else location
    life_edges = np.linspace(*life_range, n_life_bins + 1)[1:-1]
    birth_edges = np.linspace(*birth_range, n_birth_bins + 1)[1:-1]
    volume = np.zeros((len(homology_dims), n_life_bins, n_birth_bins, *-(-np.array(shape) // stride)))
    for dim, birth, death, *voxels in table:
        if dim not in homology_dims or drop_nonfinite and max(abs(birth), abs(death)) > 1e300:
            continue
        channel = homology_dims.index(dim)
        first = 0 if location[channel] == "birth" else k
        at = np.array(voxels[first:first + ndim], dtype=int)
        if np.all((at >= 0) & (at < shape)):
            life = death - birth
            index = (channel, np.sum(life_edges < life), np.sum(birth_edges < birth), *(at // stride))
            volume[index] += life ** weight_power
    return volume.reshape(-1, *volume.shape[3:])


@KINDS
def test_histogram_follows_its_definition(kind):
    for options in ({}, {"embedded": True}, {"inf_cutoff": False}):
        table = cripser.compute_ph(FIELD, **options)
        ph = as_input(table, kind)
        finite = (np.abs(table[:, 1:3]) < 1e300).all(axis=1)
        assert not finite.all()
        for settings in ({}, {"location": "death"}, {"stride": 2}, {"stride": (3, 1, 4)}, {"stride": 20},
                         {"weight_power": 1.5}, {"drop_nonfinite": False}, {"n_life_bins": 1},
                         {"homology_dims": (2, 0), "location": ("death", "birth"), "n_life_bins": 2,
                          "n_birth_bins": 3, "birth_range": (-1.0, 0.5), "life_range": (0.0, 1.0)}):
            volume, metadata = create_PH_histogram_volume(
                ph, image_shape=FIELD.shape, dtype=np.float64, return_metadata=True, **settings)
            expected = _direct_volume(
                table, FIELD.shape, **{**settings, **{key: metadata[key] for key in ("birth_range", "life_range")}})
            assert expected.any()
            np.testing.assert_allclose(np.asarray(volume), expected, rtol=1e-12, err_msg=f"{options}, {settings}")
            assert metadata["n_input_pairs"] == len(table)
            assert metadata["n_finite_pairs"] == (finite.sum() if "drop_nonfinite" not in settings else len(table))
            if "weight_power" not in settings:
                assert metadata["n_counted_pairs"] == expected.sum()
    # Voxels outside the shape are left out.
    ranges = dict(birth_range=(0, 1), life_range=(0, 1))
    volume = create_PH_histogram_volume(ph, reference_volume=np.zeros((5, 9, 6)), **ranges)
    np.testing.assert_array_equal(np.asarray(volume), _direct_volume(table, (5, 9, 6), **ranges))


def test_histogram_ranges():
    table = np.array([[0, 0.0, 9.0, *[0] * 6], [1, 2.0, 3.0, *[0] * 6], [1, 4.0, 7.0, *[0] * 6]])
    options = dict(image_shape=(2, 2), quantile_range=(0, 1), return_metadata=True)
    _, metadata = create_PH_histogram_volume(table, homology_dims=(1,), **options)
    assert (metadata["birth_range"], metadata["life_range"]) == ((2.0, 4.0), (1.0, 3.0))
    # Without an interval in dimension 2, the ranges are those of the others.
    volume, metadata = create_PH_histogram_volume(table, homology_dims=(2,), **options)
    assert not volume.any() and metadata["life_range"] == (1.0, 9.0)
    # As in a binary image.
    table = np.array([[0, 0.0, 1.0, *[0] * 6], [1, 0.0, 1.0, *[1] * 6]])
    volume, metadata = create_PH_histogram_volume(table, image_shape=(2, 2), return_metadata=True)
    assert metadata["life_range"] == (0.0, 1.0) and metadata["birth_range"] == (-0.5, 0.5)
    assert volume.sum() == 2
    # With every lifetime zero.
    one_frame = cripser.compute_zigzag(np.ones((1, 4, 4), dtype=bool))
    assert create_PH_histogram_volume(one_frame, image_shape=(4, 4)).sum() == 1


def test_histogram_rejects_invalid_options():
    ph = cripser.compute_ph(FIELD)
    for options, message in [
        (dict(stride=0), "stride"), (dict(stride=(1, 2)), "stride"), (dict(weight_power=-1), "weight_power"),
        (dict(location=("birth",)), "location"), (dict(location="both"), "location"),
        (dict(location=("birth", "x", "death")), "location"),
        (dict(weight_power=1, drop_nonfinite=False), "finite lifetime"),
    ]:
        with pytest.raises(ValueError, match=message):
            create_PH_histogram_volume(ph, image_shape=FIELD.shape, **options)


def test_histogram_of_a_tensor():
    torch = pytest.importorskip("torch")
    ph = as_input(cripser.compute_ph(FIELD)).requires_grad_()
    counts = create_PH_histogram_volume(ph, image_shape=FIELD.shape)
    assert counts.dtype == torch.float32 and not counts.requires_grad
    volume = create_PH_histogram_volume(ph, image_shape=FIELD.shape, weight_power=1, dtype=torch.float64)
    volume.sum().backward()
    counted = torch.isfinite(ph[:, 2]).double()
    np.testing.assert_array_equal(ph.grad[:, 1:3], torch.stack([-counted, counted], dim=1))
def test_persistence_image_threads_and_multichunk_autograd(monkeypatch):
    rng = np.random.default_rng(11)
    n = 70000
    births = rng.uniform(-1.0, 1.0, n)
    lifes = rng.uniform(0.0, 1.5, n)
    bc = np.linspace(-1.0, 1.0, 16)
    lc = np.linspace(0.0, 1.5, 16)
    ob1 = np.empty((n, 16), dtype=np.float64)
    ol1 = np.empty((n, 16), dtype=np.float64)
    cripser._cripser.persistenceImageFactors(births, lifes, bc, lc, 0.25, 1.5, ob1, ol1, 1)
    for nt in (0, 2, 5):
        ob = np.empty((n, 16), dtype=np.float64)
        ol = np.empty((n, 16), dtype=np.float64)
        cripser._cripser.persistenceImageFactors(births, lifes, bc, lc, 0.25, 1.5, ob, ol, nt)
        np.testing.assert_array_equal(ob, ob1)
        np.testing.assert_array_equal(ol, ol1)

    torch = pytest.importorskip("torch")
    monkeypatch.setattr(vectorization, "_PI_CHUNK", 4)
    raw = np.column_stack([
        rng.integers(0, 2, 11).astype(np.float64),
        rng.uniform(0.1, 0.8, 11),
        rng.uniform(0.9, 1.6, 11),
    ])
    settings = fit_persistence_image(raw)
    dims_t = torch.tensor(raw[:, :1], dtype=torch.float64)
    pairs_t = torch.tensor(raw[:, 1:], dtype=torch.float64, requires_grad=True)

    for power in (0.0, 0.5, 1.0, 1.5, 2.0):
        fn = lambda x: persistence_image(
            torch.cat([dims_t, x], dim=1),
            n_life_bins=3, n_birth_bins=4, weight_power=power, **settings,
        )
        assert torch.autograd.gradcheck(fn, (pairs_t,))
        if power not in (0.5,):  # fractional power has singular 2nd derivative near 0 only
            assert torch.autograd.gradgradcheck(fn, (pairs_t,))

    # Forward-mode AD and torch.func.grad across chunk boundaries.
    fn_15 = lambda x: persistence_image(
        torch.cat([dims_t, x], dim=1),
        n_life_bins=3, n_birth_bins=4, weight_power=1.5, **settings,
    )
    tangent = torch.randn_like(pairs_t)
    with torch.autograd.forward_ad.dual_level():
        dual_in = torch.autograd.forward_ad.make_dual(pairs_t.detach(), tangent)
        _, jvp_out = torch.autograd.forward_ad.unpack_dual(fn_15(dual_in))
    eps = 1e-7
    with torch.no_grad():
        fd_jvp = (fn_15(pairs_t.detach() + eps * tangent) - fn_15(pairs_t.detach() - eps * tangent)) / (2 * eps)
    np.testing.assert_allclose(jvp_out.numpy(), fd_jvp.numpy(), rtol=1e-6, atol=1e-6)

    scalar_fn = lambda x: fn_15(x).square().sum()
    func_grad = torch.func.grad(scalar_fn)(pairs_t.detach())
    jac_fwd = torch.func.jacfwd(scalar_fn)(pairs_t.detach())
    hess = torch.func.hessian(scalar_fn)(pairs_t.detach())
    out = fn_15(pairs_t)
    eg_grad, = torch.autograd.grad(out.square().sum(), pairs_t)
    np.testing.assert_allclose(func_grad.numpy(), eg_grad.numpy(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(jac_fwd.numpy(), eg_grad.numpy(), rtol=1e-12, atol=1e-12)
    assert torch.isfinite(hess).all()

    # Overlap guard on native factor buffers.
    shared = np.arange(8, dtype=np.float64)
    with pytest.raises(ValueError, match="overlap"):
        cripser._cripser.persistenceImageFactors(
            shared[:4], np.ones(4), np.zeros(1), np.zeros(1), 1.0, 1.0,
            shared[1:5, None], np.empty((4, 1)), 1,
        )

    # Extreme float32 scale stability in backward and JVP, and out-of-int64 dimension parity.
    a = 1e19
    ext_x = torch.tensor([[0.0, 0.0, a]] * 9, dtype=torch.float32, requires_grad=True)
    ext_im = persistence_image(
        ext_x, birth_range=(2 * a, 2.1 * a), life_range=(a, 2 * a), sigma=a,
        weight_power=2.0, homology_dims=(0,), n_birth_bins=16, n_life_bins=1,
    )
    ext_im.sum().backward()
    assert torch.isfinite(ext_x.grad).all()

    tiny_s = torch.tensor([[0.0, 0.0, 1.0]] * 9, dtype=torch.float32)
    with torch.autograd.forward_ad.dual_level():
        dual_tiny = torch.autograd.forward_ad.make_dual(tiny_s, torch.zeros_like(tiny_s))
        _, jvp_tiny = torch.autograd.forward_ad.unpack_dual(
            persistence_image(
                dual_tiny, birth_range=(0.0, 1.0), life_range=(0.0, 1.0),
                sigma=1e-22, n_birth_bins=2, n_life_bins=2,
            )
        )
    assert torch.isfinite(jvp_tiny).all() and not jvp_tiny.any()

    huge_dim = np.array([[1e20, 0.0, 1.0], [0.0, 2.0, 3.0]])
    im_np, meta_np = persistence_image(huge_dim, return_metadata=True)
    im_th, meta_th = persistence_image(torch.tensor(huge_dim), return_metadata=True)
    assert meta_np["homology_dims"] == meta_th["homology_dims"] == (0,)
    assert meta_np["n_counted_pairs"] == meta_th["n_counted_pairs"] == 1
    np.testing.assert_allclose(im_np, im_th.numpy(), rtol=1e-6)

    # Saved autograd memory does not grow with bin count (n_life_bins * n_birth_bins).
    big_ph = torch.tensor(
        np.column_stack([np.zeros(256), births[:256], births[:256] + lifes[:256]]),
        dtype=torch.float64, requires_grad=True,
    )
    saved_4 = []
    with torch.autograd.graph.saved_tensors_hooks(
        lambda t: (saved_4.append(t.untyped_storage().nbytes()), t)[1], lambda t: t
    ):
        _ = persistence_image(big_ph, n_life_bins=4, n_birth_bins=4, birth_range=(-1, 1), life_range=(0, 2))
    saved_64 = []
    with torch.autograd.graph.saved_tensors_hooks(
        lambda t: (saved_64.append(t.untyped_storage().nbytes()), t)[1], lambda t: t
    ):
        _ = persistence_image(big_ph, n_life_bins=64, n_birth_bins=64, birth_range=(-1, 1), life_range=(0, 2))
    # Only the 1D centers grow (+960 bytes), not (256, 64, 64) matrices.
    assert sum(saved_64) - sum(saved_4) < 4096


@KINDS
def test_histogram_dense_and_sparse_paths_agree(kind, monkeypatch):
    table = np.tile(cripser.compute_ph(FIELD), (128, 1))
    assert len(table) >= 4096
    ph = as_input(table, kind)
    monkeypatch.setattr(vectorization, "_TABLE_CHUNK", 19)
    for settings in (
        {"stride": 2},
        {"stride": 2, "weight_power": 1.5},
        {"location": ("death", "birth"), "homology_dims": (2, 0), "weight_power": 1.2},
    ):
        dense = create_PH_histogram_volume(
            ph, reference_volume=np.zeros((5, 9, 6)), dtype=np.float64,
            birth_range=(-2.0, 2.0), life_range=(0.0, 2.0), **settings,
        )
        with monkeypatch.context() as mp:
            mp.setattr(vectorization, "_HISTOGRAM_DENSE_MAX_SLOTS", 1)
            sparse = create_PH_histogram_volume(
                ph, reference_volume=np.zeros((5, 9, 6)), dtype=np.float64,
                birth_range=(-2.0, 2.0), life_range=(0.0, 2.0), **settings,
            )
        np.testing.assert_allclose(np.asarray(dense), np.asarray(sparse), rtol=1e-13, atol=1e-13)
