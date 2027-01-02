# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""Betti and Euler curves, landscapes and statistics, and their gradients."""

import itertools

import numpy as np
import pytest

import cripser
from cripser import curves, datasets
from helpers import KINDS, as_input, torch_devices

SETTINGS = dict(homology_dims=(1, 0), value_range=(-1.1, 1.3), n_bins=7)


def _table(seed=3, **options):
    field = datasets.gaussian_random_field((14, 15), sigma=1, seed=seed)
    return cripser.compute_ph(field, maxdim=1, **options)


def _bars(table, dim):
    return table[table[:, 0] == dim, 1], table[table[:, 0] == dim, 2]


def _bins(value_range, n_bins, **_):
    edges = np.linspace(*value_range, n_bins + 1)
    return edges, 0.5 * (edges[1:] + edges[:-1])


# ---- Definitions ----

@KINDS
def test_betti_curve_counts_intervals(kind):
    for options in ({}, {"embedded": True}, {"inf_cutoff": False}, {"threshold": 0.5}):
        table = _table(**options)
        edges, centers = _bins(**SETTINGS)
        values = cripser.betti_curve(as_input(table, kind), average=False, **SETTINGS)
        means = cripser.betti_curve(as_input(table, kind), dtype=np.float64, **SETTINGS)
        assert tuple(values.shape) == tuple(means.shape) == (2, 7)
        for channel, dim in enumerate((1, 0)):
            births, deaths = _bars(table, dim)
            alive = (births <= centers[:, None]) & (centers[:, None] < deaths)
            np.testing.assert_array_equal(np.asarray(values)[channel], alive.sum(axis=1))
            overlap = np.minimum(deaths, edges[1:, None]) - np.maximum(births, edges[:-1, None])
            expected = np.clip(overlap, 0, None).sum(axis=1) / (edges[1] - edges[0])
            np.testing.assert_allclose(np.asarray(means)[channel], expected, rtol=1e-11)


def test_betti_curve_at_the_ends_of_intervals_and_bins():
    # An interval contains its birth and not its death.
    table = [[0, 0.5, 1.5], [0, 0.0, 0.5], [0, 2.0, 3.0], [0, -1.0, 0.0], [0, 1.0, 1.0]]
    for average, expected in ((True, [[1.0, 0.5]]), (False, [[1, 0]])):
        curve = cripser.betti_curve(table, value_range=(0, 2), n_bins=2, average=average)
        np.testing.assert_array_equal(curve, expected)


@KINDS
def test_landscape_follows_its_definition(kind, monkeypatch):
    monkeypatch.setattr(curves, "_LANDSCAPE_BLOCKS", (2, 7))  # several blocks
    field = datasets.gaussian_random_field((30, 30), sigma=1, seed=3)
    table = cripser.compute_ph(field, maxdim=1)
    result = cripser.persistence_landscape(
        as_input(table, kind), n_layers=9, dtype=np.float64, **SETTINGS)
    assert tuple(result.shape) == (2, 9, 7)
    _, centers = _bins(**SETTINGS)
    for channel, dim in enumerate((1, 0)):
        births, deaths = _bars(table, dim)
        births, deaths = births[np.isfinite(deaths)], deaths[np.isfinite(deaths)]
        tents = np.minimum(centers[:, None] - births, deaths - centers[:, None])
        layers = -np.sort(-np.clip(tents, 0, None), axis=1).T
        expected = np.zeros((9, 7))
        expected[:len(layers)] = layers[:9]
        np.testing.assert_array_equal(np.asarray(result)[channel], expected)
    # More than nine intervals somewhere, and fewer elsewhere.
    assert layers[9].max() > 0 == result[1, 8].min()


@KINDS
def test_statistics_follow_their_definition(kind):
    table = _table()
    result = np.asarray(cripser.persistence_statistics(
        as_input(table, kind), homology_dims=(1, 0, 2), dtype=np.float64))
    assert result.shape == (3, len(cripser.PERSISTENCE_STATISTICS)) == (3, 40)
    names = cripser.PERSISTENCE_STATISTICS
    for channel, dim in enumerate((1, 0)):
        births, deaths = _bars(table[np.isfinite(table[:, 2])], dim)
        stats = dict(zip(names, result[channel]))
        for name, values in dict(birth=births, death=deaths, midpoint=(births + deaths) / 2,
                                 lifetime=deaths - births).items():
            p10, p25, p75, p90 = np.percentile(values, [10, 25, 75, 90])
            for key, value in dict(mean=values.mean(), std=values.std(), median=np.median(values),
                                   iqr=p75 - p25, range=np.ptp(values), p10=p10, p25=p25,
                                   p75=p75, p90=p90).items():
                assert stats[f"{name}_{key}"] == pytest.approx(value, rel=1e-12), (name, key)
        shares = (deaths - births) / (deaths - births).sum()
        assert stats["entropy"] == pytest.approx(-(shares * np.log(shares)).sum())
        assert stats["count"] == len(births)
        assert stats["lifetime_max"] == (deaths - births).max()
        assert stats["lifetime_sum"] == pytest.approx((deaths - births).sum())
    assert not result[2].any()


@pytest.mark.parametrize("filtration", ["V", "T"])
def test_euler_curve_is_the_alternating_sum_of_betti_curves(filtration):
    settings = dict(value_range=(0.0, 0.9), n_bins=11, dtype=np.float64)
    rng = np.random.default_rng(5)
    for shape, periodic in [
        ((40,), False), ((9,), True), ((11, 13), False), ((1, 6), False), ((7, 2), (False, True)),
        ((6, 5, 7), False), ((4, 5, 3), (True, False, True)), ((3, 4, 4, 3), False),
        ((3, 2, 3, 4), True), ((2, 1, 3, 2), False),
    ]:
        distinct = rng.random(shape)
        for image in (distinct, np.round(4 * distinct) / 4, np.where(rng.random(shape) < 0.2, np.inf, distinct),
                      distinct.astype(np.float32)):
            dims = tuple(range(len(shape) + 1))
            ph = cripser.compute_ph(image, filtration=filtration, periodic=periodic, maxdim=len(shape))
            for average in (True, False):
                expected = (-1.0) ** np.array(dims) @ cripser.betti_curve(
                    ph, homology_dims=dims, average=average, **settings)
                spread = np.repeat(image, 2, axis=-1)[..., ::2]
                for layout in (image, np.asfortranarray(image), spread, image[::-1].copy()[::-1]):
                    curve = cripser.euler_curve(layout, filtration=filtration, periodic=periodic,
                                                average=average, **settings)
                    np.testing.assert_allclose(curve, expected, rtol=0, atol=1e-10 if average else 0)


def test_euler_curve_does_not_depend_on_threads_or_the_type():
    image = np.random.default_rng(0).integers(0, 200, (60, 50, 40)).astype(np.uint8)
    one = cripser.euler_curve(image, n_threads=1, dtype=np.float64)
    for other in (image.astype(np.int64), image.astype(np.float32), image.astype(np.float64)):
        for n_threads in (0, 2, 5):
            curve = cripser.euler_curve(other, n_threads=n_threads, dtype=np.float64)
            np.testing.assert_array_equal(curve, one)
    mask = image < 100
    components_minus_holes = cripser.euler_curve(~mask, value_range=(0, 1), n_bins=1, average=False)
    ph = cripser.compute_ph(~mask)
    assert components_minus_holes == sum((-1) ** ph[ph[:, 1] == 0, 0])


def test_euler_curve_with_many_bins():
    # The number of blocks, and so the memory, is bounded for many bins.
    image = np.random.default_rng(8).random((40, 30))
    options = dict(value_range=(0, 1), dtype=np.float64)
    fine = cripser.euler_curve(image, n_bins=2 ** 17, **options)
    coarse = cripser.euler_curve(image, n_bins=8, **options)
    assert np.abs(coarse).max() > 10
    np.testing.assert_allclose(fine.reshape(8, -1).mean(axis=1), coarse, rtol=0, atol=1e-8)
    np.testing.assert_array_equal(
        fine, cripser.euler_curve(image, n_bins=2 ** 17, n_threads=1, **options))


def test_bins_of_different_width():
    # So short a range that rounding makes the second bin twice as wide.
    eps = np.finfo(np.float64).eps
    settings = dict(value_range=(1 + eps, 1 + 4 * eps), n_bins=2)
    ph = np.array([[0, 1 + eps, 1 + 2 * eps], [1, 1 + 2 * eps, np.inf]])
    np.testing.assert_array_equal(cripser.betti_curve(ph, **settings), [[1, 0], [0, 1]])


def test_ranges_of_extreme_values():
    ph, settings = np.array([[0, 5e307, 8e307]]), dict(value_range=(4e307, 1.7e308), n_bins=2)
    assert cripser.betti_curve(ph, average=False, **settings).tolist() == [[1, 0]]
    image = np.array([1.1e308, 1.4e308])
    curve = cripser.euler_curve(image, value_range=(1e308, 1.5e308), n_bins=2, average=False)
    assert curve.tolist() == [1, 1]
    # The number of bins divided by the length of the range overflows.
    curve = cripser.euler_curve(np.array([5e-307, 0]), value_range=(0, 1e-306), n_bins=1000)
    assert curve.tolist() == [1] * 1000
    assert cripser.euler_curve(np.array([1.5e308, -1e308]), value_range=(-1e308, -5e307),
                               n_bins=1, average=False).tolist() == [1]
    with pytest.raises(ValueError, match="value_range"):
        cripser.euler_curve(image, value_range=(-1e308, 1e308))


def test_statistics_of_tiny_values():
    tiny = np.array([[0, 0, 1e-170], [0, 0, 3e-170]])
    plain = tiny * [1, 1e170, 1e170]
    statistics = cripser.persistence_statistics(tiny, dtype=np.float64)[0]
    expected = cripser.persistence_statistics(plain, dtype=np.float64)[0]
    unitless = np.isin(cripser.PERSISTENCE_STATISTICS, ["count", "entropy"])
    np.testing.assert_allclose(statistics * np.where(unitless, 1, 1e170), expected, rtol=1e-12)
    mixed = cripser.persistence_statistics(np.array([[0, 0, 1e-310], [0, 0, 1e20]]))
    assert np.isfinite(mixed).all()
    assert mixed[0, cripser.PERSISTENCE_STATISTICS.index("entropy")] == 0


# ---- Ranges ----

@KINDS
def test_fit_curves_covers_a_dataset(kind):
    tables = [_table(1), _table(2), _table(2, embedded=True)]
    settings = cripser.fit_curves((as_input(t, kind) for t in tables), homology_dims=(1,))
    ends = np.concatenate([np.concatenate(_bars(t, 1)) for t in tables])
    ends = ends[np.abs(ends) < 1e300]
    assert settings == {"homology_dims": (1,), "value_range": (ends.min(), ends.max())}
    assert cripser.fit_curves(tables)["homology_dims"] == (0, 1)
    one = as_input(tables[0], kind)
    for function in (cripser.betti_curve, cripser.persistence_landscape):
        assert (function(one) == function(one, **cripser.fit_curves(one))).all()


def test_ranges_of_small_diagrams():
    assert cripser.fit_curves(np.array([[0, 2.0, np.inf]]))["value_range"] == (1.5, 2.5)
    np.testing.assert_array_equal(cripser.betti_curve([[0, 2.0, np.inf]], n_bins=2), [[0, 1]])
    np.testing.assert_array_equal(cripser.euler_curve(np.ones((3, 3)), n_bins=2), [0, 1])
    empty = np.empty((0, 9))
    settings = dict(homology_dims=(0, 1), value_range=(0, 1), n_bins=3)
    assert not cripser.betti_curve(empty, **settings).any()
    assert cripser.persistence_landscape(empty, n_layers=2, **settings).shape == (2, 2, 3)
    assert not cripser.persistence_statistics(empty, homology_dims=(0, 1)).any()
    for function in (cripser.betti_curve, cripser.persistence_landscape, cripser.fit_curves):
        with pytest.raises(ValueError, match="No finite"):
            function(empty)


def test_invalid_arguments():
    x = np.random.default_rng(0).random((8, 8))
    ph = cripser.compute_ph(x)
    for call, message in [
        (lambda: cripser.betti_curve(ph, n_bins=0), "n_bins"),
        (lambda: cripser.betti_curve(ph, value_range=(1, 1)), "min < max"),
        (lambda: cripser.betti_curve(ph, value_range=(0, np.inf)), "finite"),
        (lambda: cripser.betti_curve(ph, value_range=(1, 1 + 1e-15)), "too short"),
        (lambda: cripser.persistence_landscape(ph, n_layers=0), "n_layers"),
        (lambda: cripser.euler_curve(x, filtration="X"), "filtration"),
        (lambda: cripser.euler_curve(np.where(x > 0.9, np.nan, x)), "NaN"),
        (lambda: cripser.euler_curve(x[:, :1], periodic=True), "axis 1 has length 1"),
        (lambda: cripser.euler_curve(x, periodic=(True,)), "periodic has 1"),
        (lambda: cripser.euler_curve(x[:0]), "empty"),
        (lambda: cripser.euler_curve(np.full((2, 2), np.inf)), "no finite value"),
        (lambda: cripser.euler_curve(np.zeros((1,) * 5)), "1 to 4 axes"),
    ]:
        with pytest.raises(ValueError, match=message):
            call()


# ---- Gradients ----

def _functions():
    import cripser.torch as api

    ranges = dict(homology_dims=(0, 1), value_range=(-1.5, 1.6))

    def of_diagram(function, **options):
        return lambda x: function(api.compute_ph(x, maxdim=1), **options)

    return {
        "betti": of_diagram(api.betti_curve, **ranges),
        "landscape": of_diagram(api.persistence_landscape, n_layers=3, **ranges),
        "statistics": of_diagram(api.persistence_statistics, homology_dims=(0, 1)),
        "euler": lambda x: api.euler_curve(x, value_range=(-1.5, 1.6)),
        "euler T": lambda x: api.euler_curve(
            x, value_range=(-1.5, 1.6), filtration="T", periodic=(True, False)),
        "histogram": lambda x: api.create_PH_histogram_volume(
            api.compute_ph(x, maxdim=1), image_shape=x.shape, homology_dims=(0, 1), stride=4,
            birth_range=(-1.5, 1.6), life_range=(0, 1), weight_power=1.5, dtype=np.float64),
    }


@pytest.mark.parametrize("name", ["betti", "landscape", "statistics", "euler", "euler T", "histogram"])
def test_gradients_match_finite_differences(name):
    torch = pytest.importorskip("torch")
    function = _functions()[name]
    x = torch.tensor(datasets.gaussian_random_field((9, 10), sigma=1, seed=4), requires_grad=True)
    value = function(x)
    weight = torch.randn(value.shape, dtype=torch.float64,
                         generator=torch.Generator().manual_seed(0))
    (weight * value).sum().backward()
    assert x.grad.abs().max() > 1e-3
    step = 1e-7
    for index in itertools.product(range(0, 9, 2), range(10)):
        change = torch.zeros_like(x)
        change[index] = step
        with torch.no_grad():
            difference = (weight * (function(x + change) - function(x - change))).sum() / (2 * step)
        assert float(x.grad[index]) == pytest.approx(float(difference), abs=2e-5), index


def _image(ph, **options):
    return cripser.persistence_image(
        ph, birth_range=(0, 1), life_range=(0, 1), n_birth_bins=4, n_life_bins=5, **options)


def _volume(ph, **options):
    return cripser.create_PH_histogram_volume(
        ph, image_shape=(2, 2), birth_range=(0, 1), life_range=(0, 1), **options)


# A training step must not fail because one image has no loops, or intervals
# that are empty, equal or infinite.
def test_gradients_of_degenerate_diagrams():
    torch = pytest.importorskip("torch")
    functions = [
        (cripser.betti_curve, dict(value_range=(0, 1))), (cripser.persistence_landscape, dict(value_range=(0, 1))),
        (cripser.persistence_statistics, {}), (_image, {}), (_image, dict(normalize=True)),
        (_image, dict(weight_power=0.5)), (_volume, dict(weight_power=1)), (_volume, dict(weight_power=0.5)),
    ]
    at = [0, 0, 0, 1, 1, 0]
    for intervals in ([[0, 0.0, 1.0]], [[0, 0.0, 1.0]] * 3, [[0, 0.5, 0.5], [0, 0.0, 1.0]],
                      [[0, 0.0, 0.5], [1, 0.5, 0.5]], [[0, 0.0, np.inf], [0, 0.2, 0.4]],
                      [[0, -np.inf, 0.3], [0, 0.0, 0.0]], [[1, 0.25, np.inf]]):
        table = np.array([row + at for row in intervals])
        for function, options in functions:
            ph = torch.tensor(table, dtype=torch.float64, requires_grad=True)
            value = function(ph, homology_dims=(0, 1), **options)
            np.testing.assert_allclose(value.detach(), function(table, homology_dims=(0, 1), **options), atol=1e-7)
            gradient, = torch.autograd.grad(value.square().sum(), ph)
            assert torch.isfinite(gradient).all()
            nothing = function(ph, homology_dims=(2,), **options)
            assert not nothing.any() and not torch.autograd.grad(nothing.sum(), ph)[0].any()
    # The total lifetime has the same gradient at zero.
    total = cripser.PERSISTENCE_STATISTICS.index("lifetime_sum")
    for rows in ([[0, 0.5, 0.5], [0, 0.0, 1.0]], [[0, 0.5, 0.5], [0, 1.0, 1.0]]):
        ph = torch.tensor(rows, dtype=torch.float64, requires_grad=True)
        cripser.persistence_statistics(ph)[0, total].backward()
        assert ph.grad.tolist() == [[0.0, -1.0, 1.0]] * 2


def test_values_without_a_gradient():
    torch = pytest.importorskip("torch")
    x = torch.rand(8, 8, dtype=torch.float64, requires_grad=True)
    ph = cripser.compute_ph_torch(x)
    assert not cripser.betti_curve(ph, average=False).requires_grad
    assert not cripser.euler_curve(x, average=False).requires_grad
    with torch.no_grad():
        assert not cripser.euler_curve(x).requires_grad
    # A change of the image before the backward pass is an error, not a wrong gradient.
    y = x * 1
    curve = cripser.euler_curve(y)
    y.mul_(2)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        curve.sum().backward()


def test_torch_types_and_devices():
    torch = pytest.importorskip("torch")
    # Multiples of 1/16 are the same in every type.
    image = np.random.default_rng(2).integers(0, 17, (12, 12)) / 16
    ph = cripser.compute_ph(image, maxdim=1)
    ranges = dict(homology_dims=(0, 1), value_range=(0, 1))
    tolerances = {torch.float16: 2e-3, torch.bfloat16: 1e-2, torch.float32: 1e-6, torch.float64: 1e-6}
    for device, (dtype, tolerance) in itertools.product(torch_devices(), tolerances.items()):
        if (device, dtype) == ("mps", torch.float64):
            continue
        x = torch.tensor(image, dtype=dtype, device=device, requires_grad=True)
        table = torch.tensor(ph[:, :7], dtype=dtype, device=device, requires_grad=True)
        for source, function, array, options in (
            (x, cripser.euler_curve, image, {}), (table, cripser.betti_curve, ph, ranges),
            (table, cripser.persistence_landscape, ph, ranges),
            (table, cripser.persistence_statistics, ph, dict(homology_dims=(0, 1))),
        ):
            value = function(source, **options)
            assert (value.dtype, value.device) == (dtype, source.device)
            np.testing.assert_allclose(value.detach().cpu().double().numpy(), function(array, **options),
                                       rtol=tolerance, atol=tolerance)
            gradient, = torch.autograd.grad(value.sum(), source)
            assert gradient.dtype == dtype and torch.isfinite(gradient).all()


# ---- Euler characteristic transform ----

@pytest.mark.parametrize("filtration", ["V", "T"])
def test_euler_transform_is_that_of_height_functions(filtration):
    for ndim in (2, 3):
        mask = np.random.default_rng(1).random((9, 8, 7)[:ndim]) < 0.6
        position = np.argwhere(mask) - np.argwhere(mask).mean(0)
        radius = np.linalg.norm(position, axis=1).max()
        options = dict(n_directions=5, n_bins=11, filtration=filtration, dtype=np.float64)
        result = cripser.euler_transform(mask, rotation_invariant=False, **options)
        assert result.shape == (5, 11)
        directions = curves._directions(ndim, 5)
        np.testing.assert_allclose(np.linalg.norm(directions, axis=1), 1)
        for curve, direction in zip(result, directions):
            height = np.full(mask.shape, np.inf)
            height[mask] = position @ direction
            ph = cripser.compute_ph(height, filtration=filtration)
            betti = cripser.betti_curve(ph, homology_dims=range(ndim), value_range=(-radius, radius),
                                        n_bins=11, dtype=np.float64)
            np.testing.assert_allclose(curve, (-1.0) ** np.arange(ndim) @ betti, atol=1e-9)
        # The features that do not depend on the rotation come from these
        # curves: the mean, with its sign, and the rest of the Fourier
        # transform along the directions, or the deviation.
        rest = np.abs(np.fft.fft(result, axis=0)[1:3]) / 5 if ndim == 2 else result.std(0)[None]
        np.testing.assert_allclose(cripser.euler_transform(mask, **options), [result.mean(0), *rest], atol=1e-12)


def test_euler_transform_ignores_position_and_a_turn():
    mask = np.zeros((20, 17))
    mask[2:14, 3:6] = mask[10:14, 3:12] = 1
    result = cripser.euler_transform(mask)
    assert result.shape == (9, 32) and result.dtype == np.float32
    np.testing.assert_allclose(cripser.euler_transform(np.pad(mask, ((3, 0), (1, 9)))), result, atol=1e-6)
    for turned in (np.rot90(mask), mask[:, ::-1]):  # a mirror image is not told apart either
        np.testing.assert_allclose(cripser.euler_transform(turned), result, atol=1e-5)
    np.testing.assert_array_equal(cripser.euler_transform(5 * np.asfortranarray(mask), n_threads=1), result)


def test_euler_transform_with_a_radius():
    # Euler characteristic 1 of the square, and -1 with two holes, once all pixels are in.
    square = np.ones((7, 7))
    holes = square.copy()
    holes[3, [2, 4]] = 0
    for rotation_invariant in (True, False):
        last = [cripser.euler_transform(shape, radius=10.0, n_bins=4,
                                        rotation_invariant=rotation_invariant)[0, 3]
                for shape in (square, holes)]
        assert last == [1.0, -1.0]
    # The size of a shape, which has no effect without a radius.
    small, large = np.ones((10, 10)), np.ones((30, 30))
    first = [np.flatnonzero(cripser.euler_transform(m, radius=30)[0])[0] for m in (small, large)]
    assert first[0] > first[1] + 3


def test_euler_transform_of_small_and_invalid_masks():
    assert cripser.euler_transform(np.zeros((4, 5, 6))).shape == (2, 32)
    assert not cripser.euler_transform(np.zeros((4, 5))).any()
    dot = np.zeros((4, 5))
    dot[1, 2] = 1
    assert cripser.euler_transform(dot, rotation_invariant=False, n_bins=4).tolist() == [[0, 0, 1, 1]] * 16
    for arguments in ((np.ones(4),), (np.ones((2, 2, 2, 2)),)):
        with pytest.raises(ValueError, match="2 or 3 axes"):
            cripser.euler_transform(*arguments)
    for option in (dict(n_directions=0), dict(radius=0), dict(radius=np.inf), dict(radius=1e308),
                   dict(n_bins=0), dict(filtration="X")):
        for mask in (np.ones((3, 3)), np.zeros((3, 3))):
            with pytest.raises(ValueError):
                cripser.euler_transform(mask, **option)


def test_fast_landscape_and_grid_lookup_match_reference(monkeypatch):
    field = datasets.uniform_noise((128, 128), seed=7)
    table = cripser.compute_ph(field, maxdim=1)
    assert len(table) > 4096

    # Exact float64 landscape equality between crossing-group C++ filter and block fallback.
    opts = dict(homology_dims=(0, 1), value_range=(-2.2, 2.3), n_bins=32, n_layers=8, dtype=np.float64)
    fast = cripser.persistence_landscape(table, **opts)
    with monkeypatch.context() as mp:
        mp.setattr(curves, "_LANDSCAPE_BLOCKS", (256, 4095))
        ref = cripser.persistence_landscape(table, **opts)
    np.testing.assert_array_equal(fast, ref)

    # Multi-worker (>65536 rows) and negative-stride thread-count independence of candidate selection.
    edges, centers = _bins(value_range=(-2.2, 2.3), n_bins=32)
    big = np.tile(table[:, :3], (16, 1))
    assert len(big) > 65536
    for view in (big, big[::-1]):
        c1 = cripser._cripser.landscapeCandidates(
            view[:, 0], view[:, 1], view[:, 2], 0, cripser.utils._INF_CUTOFF, centers, 8, 1
        )
        for nt in (0, 2, 5):
            cn = cripser._cripser.landscapeCandidates(
                view[:, 0], view[:, 1], view[:, 2], 0, cripser.utils._INF_CUTOFF, centers, 8, nt
            )
            np.testing.assert_array_equal(cn, c1)

    # Unaligned buffers, packed record views, collapsed ULP centers, and out-of-int64 dimensions.
    raw_buf = bytearray(len(table) * 24 + 1)
    unaligned = np.ndarray((len(table), 3), dtype=np.float64, buffer=raw_buf, offset=1)
    unaligned[:] = table[:, :3]
    np.testing.assert_array_equal(cripser.persistence_landscape(unaligned, **opts), ref)

    packed_dtype = np.dtype([("pad", np.uint8), ("v", np.float64, (3,))], align=False)
    packed = np.empty(len(table), dtype=packed_dtype)
    packed["v"] = table[:, :3]
    np.testing.assert_array_equal(cripser.persistence_landscape(packed["v"], **opts), ref)

    u = np.spacing(1.0)
    ulp_table = np.tile([0.0, 0.0, 2.0], (4097, 1))
    np.testing.assert_array_equal(
        cripser.persistence_landscape(ulp_table, n_bins=2, n_layers=1, value_range=(1 + u, 1 + 3 * u)),
        [[[1.0, 1.0]]],
    )
    assert not cripser.persistence_landscape(
        ulp_table, homology_dims=(1 << 63,), n_bins=2, n_layers=1, value_range=(0.0, 1.0)
    ).any()

    # Exact arithmetic bin lookup on >=65536 endpoints across >=32 bins (including exact edges and infinities).
    augmented = np.vstack([
        big,
        np.column_stack([np.zeros(len(edges)), edges, edges + 0.1]),
        np.column_stack([np.zeros(len(centers)), centers - 0.1, centers]),
        [[0.0, -np.inf, np.inf], [1.0, -1e308, 1e308]],
    ])
    for side, grid in (("right", edges), ("left", centers)):
        np.testing.assert_array_equal(
            curves._grid_searchsorted(grid, augmented[:, 1], side=side),
            np.searchsorted(grid, augmented[:, 1], side=side),
        )
        np.testing.assert_array_equal(
            curves._grid_searchsorted(grid, augmented[:, 2], side=side),
            np.searchsorted(grid, augmented[:, 2], side=side),
        )

    # Chunked fit_curves across small chunk boundaries and out-of-int64 dimensions.
    fitted_default = cripser.fit_curves([table])
    with monkeypatch.context() as mp:
        mp.setattr(curves, "_TABLE_CHUNK", 127)
        assert cripser.fit_curves([table]) == fitted_default
        assert cripser.fit_curves([table], homology_dims=(1, 0)) == cripser.fit_curves(
            table, homology_dims=(1, 0)
        )
    huge_dim = np.array([[1e20, 0.0, 1.0], [0.0, 2.0, 3.0]])
    assert cripser.fit_curves(huge_dim) == {"homology_dims": (0,), "value_range": (2.0, 3.0)}

    # Tied positive tent heights on a >4096-row tensor route reverse and forward AD identically.
    torch = pytest.importorskip("torch")
    tied_np = np.vstack([table[:, :3], [[0.0, -0.5, 0.5], [0.0, -0.5, 0.5], [1.0, -0.4, 0.6]]])
    ph_fast = torch.tensor(tied_np, dtype=torch.float64, requires_grad=True)
    loss_fast = (cripser.persistence_landscape(ph_fast, n_bins=16, n_layers=4, value_range=(-2.0, 2.0)) ** 2).sum()
    loss_fast.backward()

    ph_ref = torch.tensor(tied_np, dtype=torch.float64, requires_grad=True)
    with monkeypatch.context() as mp:
        mp.setattr(curves, "_LANDSCAPE_BLOCKS", (256, 4095))
        loss_ref = (cripser.persistence_landscape(ph_ref, n_bins=16, n_layers=4, value_range=(-2.0, 2.0)) ** 2).sum()
        loss_ref.backward()
    np.testing.assert_array_equal(ph_fast.grad.numpy(), ph_ref.grad.numpy())

    # Forward-mode AD on a requires_grad=False dual tensor with ties agrees with reverse-mode AD.
    base_dual = torch.tensor([[0.0, 0.0, 2.0]], dtype=torch.float64).repeat(4097, 1)
    base_dual[-1, 2] = 3.0
    tang = torch.zeros_like(base_dual)
    tang[:, 1] = torch.arange(1, 4098, dtype=torch.float64) / 4097
    opts = dict(n_bins=1, n_layers=1, value_range=(0.0, 1.0))
    for last_birth in (0.0, -0.25):
        # At x=0.5 a later death alone does not break the tie. The selected
        # index may depend on the partition implementation.
        base_dual[-1, 1] = last_birth
        leaf = base_dual.clone().requires_grad_()
        grad, = torch.autograd.grad(cripser.persistence_landscape(leaf, **opts).sum(), leaf)
        with torch.autograd.forward_ad.dual_level():
            dual_ph = torch.autograd.forward_ad.make_dual(base_dual, tang)
            _, jvp_val = torch.autograd.forward_ad.unpack_dual(
                cripser.persistence_landscape(dual_ph, **opts)
            )
        assert jvp_val.item() == (grad * tang).sum().item()
        assert -1.0 <= jvp_val.item() < 0
        if last_birth < 0:
            assert jvp_val.item() == -1.0
