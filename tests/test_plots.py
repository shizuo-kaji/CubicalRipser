# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
import numpy as np
import pytest

mpl = pytest.importorskip("matplotlib")
mpl.use("Agg")
import matplotlib.pyplot as plt

import cripser


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_plot_diagrams_draws_infinite_births_beside_the_others():
    largest = np.finfo(np.float64).max
    finite = np.array([[0.0, 1.0], [0.25, 0.5]])
    for minus_infinity in (-np.inf, -largest):
        ax = cripser.plot_diagrams([finite, np.array([[minus_infinity, 0.5], [minus_infinity, largest]])])
        x, y = ax.collections[1].get_offsets().T
        left, right = ax.get_xlim()
        assert left < x[0] == x[1] < 0 and right < 2
        assert y[0] == 0.5 and 1 < y[1] < ax.get_ylim()[1] < 2
        assert {text.get_text() for text in ax.texts} == {"inf", "-inf"}
        ax.figure.canvas.draw()


def test_plot_diagrams_leaves_out_deaths_at_minus_infinity():
    # Two components born at -inf meet in the frame, at -DBL_MAX.
    arr = np.zeros((3, 3))
    arr[0, 0] = arr[2, 2] = np.inf
    ph = cripser.compute_ph(arr, embedded=True, maxdim=0)
    assert [-np.inf, -np.finfo(np.float64).max] in ph[:, 1:3].tolist()
    ax = cripser.plot_diagrams(ph)
    points = np.concatenate([c.get_offsets() for c in ax.collections])
    assert len(points) == np.count_nonzero(ph[:, 2] > -np.finfo(np.float64).max) == len(ph) - 1


def _edges(collection):
    """The edges of a drawn cycle, as pairs of points (y, x)."""
    path, = collection.get_paths()
    points = path.vertices.reshape(-1, 3, 2)
    assert np.isnan(points[:, 2]).all() and np.isfinite(points[:, :2]).all()
    return points[:, :2]


def _colors(ax):
    return {c.get_label(): mpl.colors.to_hex(c.get_facecolor()[0]) for c in ax.collections}


def _points(ax):
    return [c.get_offsets().tolist() for c in ax.collections], _colors(ax), ax.get_xlim()


def test_plot_diagrams_accepts_every_kind_of_table():
    ph = cripser.compute_ph(cripser.datasets.gaussian_random_field((16, 16), sigma=1, seed=0), maxdim=1)
    inputs = [ph, ph[:, :3], cripser.group_by_dim(ph), cripser.to_gudhi_diagrams(ph)]
    try:
        import torch
    except ImportError:
        pass
    else:
        tensor = torch.tensor(ph, requires_grad=True)
        inputs += [tensor, cripser.group_by_dim(tensor)]
    expected = _points(cripser.plot_diagrams(ph))
    for diagrams in inputs:
        assert _points(cripser.plot_diagrams(diagrams)) == expected
    _, ax = plt.subplots()
    assert cripser.plot_diagrams(ph, ax=ax, show=False) is ax and _points(ax) == expected
    hollow_sphere = np.where(cripser.datasets.sphere((5,) * 4) <= 0.85, 0.0, 1.0)
    ax = cripser.plot_diagrams(cripser.compute_ph(hollow_sphere), labels=["a", "b", "c", "d"])
    assert [text.get_text() for text in ax.get_legend().get_texts()] == ["a", "d"]


def test_plot_diagrams_color_of_a_dimension_is_fixed():
    ball = np.pad(np.ones((3, 3, 3)), 1)
    ball = np.pad(ball, 1, constant_values=1.0)
    full = _colors(cripser.plot_diagrams(cripser.compute_ph(ball)))
    top = _colors(cripser.plot_diagrams(cripser.compute_ph(ball, top_dim=True)))
    alone = _colors(cripser.plot_diagrams([cripser.select_pairs(cripser.compute_ph(ball), dim=2)]))
    named = _colors(cripser.plot_diagrams(cripser.compute_ph(ball, top_dim=True), labels=["voids"]))
    assert full["H2"] == top["H2"] == alone["H2"] == named["voids"] == mpl.colors.to_hex("C2")
    # The same dimension of two images.
    h2 = cripser.select_pairs(cripser.compute_ph(ball), dim=2)
    assert len(set(_colors(cripser.plot_diagrams([h2, h2 + 0.1], labels=["a", "b"])).values())) == 2


def test_plot_diagrams_limits(recwarn):
    ax = cripser.plot_diagrams(cripser.compute_ph(np.full((4, 4), 5.0)))
    assert np.ptp(ax.get_xlim()) > 0.1 and ax.get_xlim()[0] < 5 < ax.get_xlim()[1]
    ax = cripser.plot_diagrams(np.array([[0.0, 1.0], [0.5, np.inf]]))
    np.testing.assert_allclose(ax.get_xlim(), (-0.08, 1.08))
    np.testing.assert_allclose(ax.get_ylim(), (-0.08, 1.23))
    left, right = cripser.plot_diagrams(np.array([[1e9, 1e9 + 1]])).get_xlim()
    assert 1 < right - left < 2
    empty = cripser.plot_diagrams(np.empty((0, 9)))
    assert empty.get_legend() is None
    zoomed = cripser.plot_diagrams(np.array([[0.0, 1.0]]), value_range=(0, 10))
    np.testing.assert_allclose(zoomed.get_xlim(), (-0.8, 10.8))
    assert not recwarn.list


def _check_plotted_cycles(filtration, embedded, periodic):
    image = np.random.default_rng(6).random((7, 11))
    options = dict(filtration=filtration, embedded=embedded, periodic=periodic)
    ph, cycles = cripser.compute_ph(image, maxdim=1, representatives=True, **options)
    rows, index = cripser.select_pairs(ph, dim=1, return_index=True)
    ax = cripser.plot_cycles([cycles[i] for i in index], image=image, **options)
    (left, right), (bottom, top) = ax.get_xlim(), ax.get_ylim()
    wraps = (periodic,) * 2 if isinstance(periodic, bool) else periodic
    # The middle of every edge is on the image, or in the padding.
    lines = cripser.plot_cycles([cycles[i] for i in index], image=image, overlay=False, **options)
    middles = np.concatenate([_edges(collection).mean(1) for collection in lines.collections])
    for coordinate, axis in ((0, 1), (1, 0)):
        padding = 1 if embedded and not wraps[axis] else 0
        assert middles[:, coordinate].min() >= -0.5 - padding
        assert middles[:, coordinate].max() <= image.shape[axis] - 0.5 + padding
    points = np.concatenate([_edges(collection) for collection in ax.collections])
    for limits, size, coordinate, wrapped in (((left, right), 11, 0, wraps[1]), ((top, bottom), 7, 1, wraps[0])):
        if embedded and not wrapped:  # the padding is visible
            assert limits[0] <= points[..., coordinate].min() and points[..., coordinate].max() <= limits[1]
        else:
            assert limits == (-0.5, size - 0.5)
    values = np.pad(-image if embedded else image, 2, constant_values=-np.inf if embedded else np.inf)
    for axis in (0, 1):
        if wraps[axis]:
            n = image.shape[axis]
            values = np.take(values, 2 + np.arange(-2, n + 2) % n, axis=axis)
    checked = 0
    for collection, (_, birth, *_rest) in zip(ax.collections, rows):
        entries = []
        for (y0, x0), (y1, x1) in _edges(collection):
            if filtration == "V":  # an edge joins two pixels
                near = values[int(x0) + 2, int(y0) + 2], values[int(x1) + 2, int(y1) + 2]
                entries.append(max(near))
            else:  # an edge separates two pixels
                x, y = (x0 + x1) / 2, (y0 + y1) / 2
                near = [values[int(np.floor(x + a)) + 2, int(np.floor(y + b)) + 2]
                        for a, b in ([(0.5, 0.5), (-0.5, 0.5)] if x0 == x1 else [(0.5, 0.5), (0.5, -0.5)])]
                entries.append(min(near))
        if birth > -1e300:
            assert max(entries) == birth
            checked += 1
    assert checked > 3
    plt.close("all")


@pytest.mark.parametrize("filtration", ["V", "T"])
def test_plotted_cycles_lie_on_the_pixels_that_create_them(filtration):
    for embedded in (False, True):
        for periodic in (False, True, (True, False), (False, True)):
            _check_plotted_cycles(filtration, embedded, periodic)


def test_periodic_copies_stop_at_the_border():
    # A pixel at the border, whose loop in the T-construction has one edge at the seam.
    cycle = [[0, 1, 0, 0], [0, 2, 0, 0], [0, 1, 0, 1], [1, 1, 0, 1]]
    ax = cripser.plot_cycle(cycle, image=np.zeros((3, 3)), overlay=False, filtration="T", periodic=True)
    edges = _edges(ax.collections[0])
    assert len(edges) == 5 and edges[4].tolist() == [[0.5, 2.5], [1.5, 2.5]]


def test_cycles_match_imshow():
    image = np.ones((6, 9))
    image[1:4, 5:8] = 0
    image[2, 6] = 1
    ph, cycles = cripser.compute_ph(image, maxdim=1, representatives=True)
    _, index = cripser.select_pairs(ph, dim=1, return_index=True)
    own = cripser.plot_cycle(cycles[index[0]], image=image)
    fig, ax = plt.subplots()
    ax.imshow(image)
    cripser.plot_cycle(cycles[index[0]], ax=ax)
    bare = cripser.plot_cycle(cycles[index[0]])
    for other in (ax, bare):
        np.testing.assert_array_equal(_edges(other.collections[0]), _edges(own.collections[0]))
        assert other.yaxis_inverted()
        assert np.isfinite(other.get_xlim() + other.get_ylim()).all()
    assert ax.get_xlim() == own.get_xlim() and ax.get_ylim() == own.get_ylim()
    segments = _edges(own.collections[0])
    assert segments.min((0, 1)).tolist() == [5, 1] and segments.max((0, 1)).tolist() == [7, 3]
    assert ax.get_legend() is None and len(own.images) == 1
    both = cripser.plot_cycles([cycles[index[0]]] * 2, image=image, labels=["a", "b"])
    assert len(both.images) == 1 and len(both.collections) == 2
    assert [text.get_text() for text in both.get_legend().get_texts()] == ["a", "b"]
    alone = cripser.plot_cycle(cycles[index[0]], image=image, overlay=False, label="c")
    assert not alone.images and [text.get_text() for text in alone.get_legend().get_texts()] == ["c"]


def _numbers(ax):
    return {t.get_text(): t.xy for t in ax.texts if isinstance(t, mpl.text.Annotation)}


@pytest.mark.parametrize("filtration", ["V", "T"])
def test_plot_features_numbers_agree(filtration):
    image = cripser.datasets.gaussian_random_field((20, 30), sigma=2, seed=1)
    ph, cycles = cripser.compute_ph(image, maxdim=1, representatives=True, filtration=filtration)
    left, right = cripser.plot_features(image, ph, top=14, cycles=cycles, filtration=filtration)
    rows = cripser.select_pairs(ph, top=14)
    on_image, on_diagram = _numbers(left), _numbers(right)
    assert set(on_image) == set(on_diagram) == {str(k) for k in range(1, 15)}
    for k, row in enumerate(rows, 1):
        y, x = on_image[str(k)]
        dim, birth, death = row[:3]
        assert image[int(x), int(y)] == (birth if dim == 0 else death)
        assert on_diagram[str(k)][0] == birth
        if np.isfinite(death):
            assert on_diagram[str(k)][1] == death
    assert len(left.collections) == np.count_nonzero(rows[:, 0] == 1) > 0
    everything = cripser.plot_features(image, cripser.select_pairs(ph, dim=1), top=None)
    assert len(_numbers(everything[1])) == np.count_nonzero(ph[:, 0] == 1)


def test_plot_features_of_signals_and_of_the_frame():
    signal = np.array([0.0, 3, 1, 4, 2])
    left, _ = cripser.plot_features(signal, cripser.compute_ph(signal))
    assert _numbers(left) == {"1": (0, 0.0), "2": (2, 1.0), "3": (4, 2.0)}
    image = cripser.datasets.gaussian_random_field((12, 12), sigma=1, seed=1)
    ph = cripser.compute_ph(image, maxdim=1, embedded=True)
    left, right = cripser.plot_features(image, ph, embedded=True)
    assert "1" in _numbers(right) and "1" not in _numbers(left)  # born in the frame
    right.figure.canvas.draw()


def test_plot_extends_to_cycles_in_the_padding():
    image = np.zeros((9, 12))
    image[:4, 3:6] = -1.0  # touches the border
    ph, cycles = cripser.compute_ph(image, maxdim=1, embedded=True, representatives=True)
    _, rows = cripser.select_pairs(ph, dim=1, return_index=True)
    ax = cripser.plot_cycles([cycles[i] for i in rows], image=image, embedded=True)
    assert ax.get_xlim() == (-1.5, 12.5) and ax.get_ylim() == (9.5, -1.5)
    # Cycles that stay inside leave the limits alone.
    square = [[2, 2, 0, 0], [2, 2, 0, 1], [3, 2, 0, 1], [2, 3, 0, 0]]
    ax = cripser.plot_cycle(square, image=image, embedded=True)
    assert ax.get_xlim() == (-0.5, 11.5) and ax.get_ylim() == (8.5, -0.5)


def test_plot_barcode():
    table = np.array([[1, 2.0, 3.0], [0, 4.0, 4.0], [0, 1.0, np.inf], [1, -np.inf, 2.0]])
    ax = cripser.plot_barcode(table)
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["H0", "H1"]
    h0, h1 = (np.array(c.get_segments()) for c in ax.collections)
    left, right = ax.get_xlim()
    assert h0[:, :, 0].tolist() == [[1, right], [4, 4]] and h1[:, :, 0].tolist() == [[left, 2], [2, 3]]
    assert h0[:, 0, 1].tolist() == [0, 1] and h1[:, 0, 1].tolist() == [2, 3]
    drawn = {line.get_marker(): line.get_xdata().tolist() for line in ax.lines}
    assert drawn == {".": [4.0], ">": [right], "<": [left]}
    # An empty line that is not clipped would count as a point at the corner of the figure.
    assert not cripser.plot_barcode(table[:1]).lines
    # As in plot_diagrams, an interval from minus infinity to minus infinity is left out.
    largest = np.finfo(np.float64).max
    frame = np.array([[0, -largest, -largest], [0, -largest, largest], [0, 1.0, 2.0]])
    ax = cripser.plot_barcode(frame)
    assert len(ax.collections[0].get_segments()) == 2
    assert [line.get_marker() for line in ax.lines] == [">", "<"]
    cripser.plot_barcode(table[:0])


def test_plot_curves_draws_values_at_bin_centers():
    ph = cripser.compute_ph(cripser.datasets.gaussian_random_field((16, 16), sigma=1, seed=0), maxdim=1)
    settings = cripser.fit_curves(ph)
    low, high = settings["value_range"]
    centers = low + (np.arange(8) + 0.5) * (high - low) / 8
    curves = cripser.betti_curve(ph, n_bins=8, average=False, **settings)
    ax = cripser.plot_curves(curves, **settings)
    for dim, line in enumerate(ax.lines):
        np.testing.assert_allclose(line.get_xdata(), centers)
        np.testing.assert_array_equal(line.get_ydata(), curves[dim])
        inside = [np.count_nonzero((ph[:, 0] == dim) & (ph[:, 1] <= x) & (ph[:, 2] > x)) for x in line.get_xdata()]
        assert inside == line.get_ydata().tolist()
    landscape = cripser.persistence_landscape(ph, n_layers=3, n_bins=8, **settings)
    ax = cripser.plot_curves(landscape, **settings)
    assert len(ax.lines) == 6 and len(ax.get_legend().get_texts()) == 2
    np.testing.assert_array_equal(ax.lines[4].get_ydata(), landscape[1, 1])
    ax = cripser.plot_curves(np.arange(4.0), value_range=(0, 1))
    assert len(ax.lines) == 1 and ax.get_legend() is None


def test_plot_persistence_image_centers_pixels_on_their_values():
    ph = cripser.compute_ph(cripser.datasets.gaussian_random_field((16, 16), sigma=1, seed=0), maxdim=1)
    settings = cripser.fit_persistence_image(ph)
    image, metadata = cripser.persistence_image(ph, n_birth_bins=5, n_life_bins=7, return_metadata=True, **settings)
    axes = cripser.plot_persistence_image(image, **settings)
    assert [ax.get_title() for ax in axes] == ["H0", "H1"]
    for ax, channel in zip(axes, image):
        shown, = ax.images
        left, right, bottom, top = shown.get_extent()
        np.testing.assert_allclose(left + (np.arange(5) + 0.5) * (right - left) / 5, metadata["birth_centers"])
        np.testing.assert_allclose(bottom + (np.arange(7) + 0.5) * (top - bottom) / 7, metadata["life_centers"], atol=1e-12)
        np.testing.assert_array_equal(shown.get_array(), channel)
        assert shown.get_clim() == (0, image.max())
    _, ax = plt.subplots()
    assert cripser.plot_persistence_image(image[0], birth_range=(0, 1), life_range=(0, 1), axes=ax, colorbar=False)[0] is ax


def test_plot_persistence_image_with_one_bin():
    ranges = dict(birth_range=(0, 1), life_range=(0, 2))
    for n_birth_bins, n_life_bins in [(1, 1), (1, 5), (4, 1)]:
        image, metadata = cripser.persistence_image(
            np.array([[0, 0.2, 0.9]]), n_birth_bins=n_birth_bins, n_life_bins=n_life_bins,
            return_metadata=True, **ranges)
        ax, = cripser.plot_persistence_image(image, **ranges)
        left, right, bottom, top = ax.images[0].get_extent()
        for low, high, name in ((left, right, "birth_centers"), (bottom, top, "life_centers")):
            borders = np.linspace(low, high, len(metadata[name]) + 1)
            np.testing.assert_allclose((borders[:-1] + borders[1:]) / 2, metadata[name], atol=1e-12)


def test_new_plots_on_given_axes_and_of_tensors():
    torch = pytest.importorskip("torch")
    image = cripser.datasets.gaussian_random_field((16, 16), sigma=2, seed=0)
    ph = cripser.compute_ph(image, maxdim=1)
    curves = cripser.fit_curves(ph)
    ranges = cripser.fit_persistence_image(ph)

    def draw(table, fig):
        axes = fig.subplots(2, 3).ravel()
        assert all(a is b for a, b in zip(cripser.plot_features(image, table, top=3, axes=axes[:2]), axes))
        assert cripser.plot_barcode(table, ax=axes[2]) is axes[2]
        assert cripser.plot_curves(cripser.betti_curve(table, **curves), **curves, ax=axes[3]) is axes[3]
        panels = cripser.plot_persistence_image(
            cripser.persistence_image(table, **ranges), **ranges, axes=axes[4:])
        assert list(panels) == list(axes[4:])
        fig.canvas.draw()
        return np.asarray(fig.canvas.buffer_rgba())

    pictures = [draw(table, plt.figure(figsize=(9, 6)))
                for table in (ph, torch.tensor(ph, requires_grad=True))]
    np.testing.assert_array_equal(*pictures)


def test_invalid_input_leaves_no_figure():
    ph, cycles = cripser.compute_ph(np.random.default_rng(0).random((4, 4)), representatives=True)
    square = [[0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [1, 0, 0, 1]]
    image = np.ones((1, 4, 4))
    bar = np.array([[0.0, 1.0]])
    unit = dict(birth_range=(0, 1), life_range=(0, 1))
    for call, message in (
        (lambda: cripser.plot_diagrams(bar[0]), None),
        (lambda: cripser.plot_diagrams([ph, ph]), "one homology dimension"),
        (lambda: cripser.plot_diagrams(bar, value_range=(1, 1)), "value_range"),
        (lambda: cripser.plot_diagrams(bar, value_range=(-1e308, 1e308)), None),
        (lambda: cripser.plot_curves(np.zeros((2, 8)), value_range=(1, 1)), None),
        (lambda: cripser.plot_curves(np.zeros((2, 0)), value_range=(0, 1)), None),
        (lambda: cripser.plot_curves(np.zeros((2, 8)), value_range=(0, 1), labels=["one"]), "for each curve"),
        (lambda: cripser.plot_persistence_image(image, birth_range=(2, 1), life_range=(0, 1)), None),
        (lambda: cripser.plot_persistence_image(image, birth_range=(0, 1), life_range=(1, 1)), None),
        (lambda: cripser.plot_persistence_image(image[:0], **unit), None),
        (lambda: cripser.plot_persistence_image(image[:, :0], **unit), None),
        (lambda: cripser.plot_features(np.zeros((4, 4)), bar), None),
        (lambda: cripser.plot_features(np.zeros((4, 4)), np.array([1.0, 2.0, 3.0])), None),
        (lambda: cripser.plot_features(np.zeros((3, 3, 3)), ph), "one or two axes"),
        (lambda: cripser.plot_features(np.zeros((4, 4)), ph, cycles=[]), "cycles"),
        (lambda: cripser.plot_cycle(square, image=np.zeros((2, 2, 2))), None),
        (lambda: cripser.plot_cycle(square, image=np.zeros(5), overlay=False, periodic=True), None),
        (lambda: cripser.plot_cycle(square, image=np.zeros((0, 3))), None),
        (lambda: cripser.plot_cycle([[0, 0, 0, 2]]), "Planar H_1"),
        (lambda: cripser.plot_cycles(cycles), "H1"),
    ):
        with pytest.raises(ValueError, match=message):
            call()
        assert not plt.get_fignums()
