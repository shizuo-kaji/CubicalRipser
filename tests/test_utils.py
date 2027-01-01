# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
import numpy as np
import pytest

from cripser import (
    betti_numbers,
    compute_ph,
    compute_ph_batch,
    dual_embedding,
    finite_lifetimes,
    select_pairs,
    to_gudhi_diagrams,
    to_gudhi_persistence,
    group_by_dim,
    datasets,
)


def test_dual_embedding_takes_the_minimum_of_the_neighbours():
    np.testing.assert_array_equal(dual_embedding(np.array([[5.0, 2.0], [3.0, 7.0]])),
                                  [[5.0, 2.0, 2.0], [3.0, 2.0, 2.0], [3.0, 3.0, 7.0]])
    arr = np.random.default_rng(0).random((4, 3, 2))
    out = dual_embedding(arr)
    assert out.shape == (5, 4, 3)
    for index in np.ndindex(*out.shape):
        assert out[index] == arr[tuple(slice(max(i - 1, 0), i + 1) for i in index)].min()


def test_compute_ph_checks_the_filtration():
    arr = np.random.default_rng(0).random((5, 6))
    np.testing.assert_array_equal(compute_ph(arr, filtration="t"), compute_ph(arr, filtration="T"))
    with pytest.raises(ValueError, match="filtration must be"):
        compute_ph(arr, filtration="X")


def _kinds():
    yield np.asarray
    try:
        import torch
    except ImportError:
        return
    yield lambda table: torch.tensor(table, requires_grad=True)
    yield lambda table: torch.tensor(table, dtype=torch.float32)


def _values(result):
    return result.detach().numpy() if hasattr(result, "detach") else result


def test_infinite_values_in_every_converter():
    image = datasets.uniform_noise((6, 7), seed=2)
    for raw, embedded in ((False, False), (True, False), (False, True), (True, True)):
        ph = compute_ph(image, maxdim=1, inf_cutoff=not raw, embedded=embedded)
        plain = np.where(np.abs(ph) > 1e300, np.copysign(np.inf, ph), ph)
        diagrams = to_gudhi_diagrams(ph)
        for dim in (0, 1):
            np.testing.assert_array_equal(diagrams[dim], plain[plain[:, 0] == dim, 1:3])
        assert to_gudhi_persistence(ph) == [(int(d), (b, e)) for d, b, e in plain[:, :3]]
        finite = plain[np.isfinite(plain[:, 1:3]).all(1)]
        for kind in _kinds():
            for dim in (None, 0, 1):
                rows = finite if dim is None else finite[finite[:, 0] == dim]
                np.testing.assert_allclose(
                    _values(finite_lifetimes(kind(ph), dim)), rows[:, 2] - rows[:, 1], atol=1e-6)
    assert not np.array_equal(ph[:, 1], plain[:, 1])  # -DBL_MAX occurs


def test_group_by_dim():
    hollow_sphere = np.where(datasets.sphere((5,) * 4) <= 0.85, 0.0, 1.0)
    groups = group_by_dim(compute_ph(hollow_sphere, maxdim=3))
    assert [g.shape for g in groups] == [(1, 11), (0, 11), (0, 11), (1, 11)]
    ph = compute_ph(np.zeros((5, 5)), maxdim=1)
    assert len(group_by_dim(ph)) == 1
    assert [g.shape for g in group_by_dim(ph, maxdim=1)] == [(1, 9), (0, 9)]
    assert [d.shape for d in to_gudhi_diagrams(ph, maxdim=1)] == [(1, 2), (0, 2)]
    assert [len(g) for g in group_by_dim(ph[:0], maxdim=2)] == [0, 0, 0]
    ph = compute_ph(datasets.uniform_noise((6, 7), seed=2), maxdim=1)
    assert len(group_by_dim(ph, maxdim=0)) == 1
    for kind in _kinds():
        table = kind(ph)
        for dim, group in enumerate(group_by_dim(table)):
            assert type(group) is type(table)
            np.testing.assert_allclose(_values(group), ph[ph[:, 0] == dim], rtol=1e-6)


def test_group_by_dim_of_a_type_without_numpy_equivalent():
    torch = pytest.importorskip("torch")
    groups = group_by_dim(torch.tensor([[0.0] * 9, [1.0] * 9], dtype=torch.bfloat16))
    assert [len(g) for g in groups] == [1, 1] and groups[0].dtype == torch.bfloat16


def test_select_pairs_meets_every_condition():
    image = datasets.uniform_noise((12, 13), seed=1)
    ph = compute_ph(image, maxdim=1)
    dims, births, deaths = ph[:, :3].T
    lives = deaths - births
    for options, keep in [
        ({}, lives > -1),
        (dict(dim=1), dims == 1),
        (dict(dim=(0, 1), finite=True), np.isfinite(lives)),
        (dict(birth_range=(0.2, 0.5)), (births >= 0.2) & (births <= 0.5)),
        (dict(birth_range=(None, 0.5), dim=0), (births <= 0.5) & (dims == 0)),
        (dict(death_range=(0.5, None)), deaths >= 0.5),
        (dict(life_range=(0.3, None)), lives >= 0.3),
        (dict(life_range=(0.1, 0.3), death_range=(None, 0.6)), (lives >= 0.1) & (lives <= 0.3) & (deaths <= 0.6)),
    ]:
        rows, index = select_pairs(ph, return_index=True, **options)
        np.testing.assert_array_equal(index, np.flatnonzero(keep))
        np.testing.assert_array_equal(rows, ph[keep])
        np.testing.assert_array_equal(select_pairs(ph, **options), ph[keep])
    limit = np.sort(lives[dims == 1])[-3]  # Both ends of a range are included.
    assert len(select_pairs(ph, dim=1, life_range=(limit, limit))) == 1


def test_select_pairs_ranks_by_lifetime():
    table = np.array([[0, 0, 1.0], [1, 0, 3], [0, 0, np.inf], [1, 5, 8], [1, 1, 2], [0, -np.inf, -np.inf]])
    assert select_pairs(table, top=4, return_index=True)[1].tolist() == [2, 1, 3, 0]
    assert select_pairs(table, top=2, finite=True, return_index=True)[1].tolist() == [1, 3]
    assert select_pairs(table, top=99, return_index=True)[1].tolist() == [2, 1, 3, 0, 4, 5]
    raw = np.where(np.isinf(table), np.copysign(np.finfo(float).max, table), table)
    assert select_pairs(raw, top=4, return_index=True)[1].tolist() == [2, 1, 3, 0]
    assert select_pairs(table[:0], top=3).shape == (0, 3)
    assert select_pairs(table, top=0).shape == (0, 3)
    for options in (dict(top=-1), dict(life_range=(2, 1)), dict(birth_range=(np.nan, 1))):
        with pytest.raises(ValueError):
            select_pairs(table, **options)


@pytest.mark.parametrize("filtration", ["V", "T"])
def test_select_pairs_in_a_region(filtration):
    rings = np.ones((9, 20))
    for left in (1, 11):
        rings[2:7, left:left + 5] = 0
        rings[3:6, left + 1:left + 4] = 1
    region = np.zeros(rings.shape, dtype=int)
    region[3:6, 12:15] = 7  # the hole of the second ring
    ph = compute_ph(rings, filtration=filtration, maxdim=1)
    (row,) = select_pairs(ph, dim=1, mask=region)
    assert region[tuple(row[6:8].astype(int))] and not region[tuple(row[3:5].astype(int))]
    (row,) = select_pairs(ph, dim=0, mask=np.arange(20) * np.ones((9, 1)) >= 11, finite=True)
    assert row[4] >= 11
    # A void is at its destroyer, a tunnel at its creator, and a point of the frame nowhere.
    ball = np.pad(np.pad(np.ones((3, 3, 3)), 1), 1, constant_values=1.0)
    ph = compute_ph(ball, filtration=filtration)
    void = select_pairs(ph, dim=2)
    np.testing.assert_array_equal(select_pairs(ph, dim=2, mask=ball), void)
    assert len(void) == 1 and not len(select_pairs(ph, dim=2, mask=ball == 0))
    embedded = compute_ph(-rings, filtration=filtration, embedded=True)
    assert len(select_pairs(embedded, dim=0, mask=np.ones(rings.shape))) == np.count_nonzero(
        (embedded[:, 0] == 0) & (embedded[:, 3] >= 0))
    for table, region in ((ph[:, :3], ball), (ph, np.array(True))):
        with pytest.raises(ValueError, match="coordinates"):
            select_pairs(table, mask=region)
    assert len(select_pairs(ph, mask=np.zeros((0, 5)))) == 0
    # A hole that is never filled is at its creator.
    ph = compute_ph(np.where(rings < rings.max(), rings, np.inf), filtration=filtration, maxdim=1)
    unfilled = select_pairs(ph, dim=1, death_range=(np.inf, None))
    assert len(unfilled) and np.all(unfilled[:, 6] == -1)
    np.testing.assert_array_equal(select_pairs(unfilled, mask=rings < rings.max()), unfilled)


def test_selected_rows_of_a_tensor_have_a_gradient():
    torch = pytest.importorskip("torch")
    table = torch.tensor([[0, 0, 1.0], [1, 0, 3.0], [1, 0, 2.0]], requires_grad=True)
    rows, index = select_pairs(table, dim=1, top=1, return_index=True)
    assert index.tolist() == [1]
    finite_lifetimes(rows).sum().backward()
    assert table.grad.tolist() == [[0, 0, 0], [0, -1, 1], [0, 0, 0]]


@pytest.mark.parametrize("filtration", ["V", "T"])
def test_betti_numbers(filtration):
    rng = np.random.default_rng(3)
    for shape in ((1,), (30,), (1, 9), (12, 1), (12, 9), (1, 6, 5), (7, 6, 5),
                  (1, 5, 4, 3), (4, 1, 5, 3), (4, 4, 5, 3)):
        for fill in (0.0, 0.4, 0.7, 1.0):
            mask = rng.random(shape) < fill
            numbers = betti_numbers(mask, filtration=filtration)
            ph = compute_ph(np.where(mask, 0.0, np.inf), filtration=filtration)
            expected = [np.count_nonzero(ph[:, 0] == dim) for dim in range(mask.ndim)]
            assert numbers.tolist() == expected and numbers.dtype.kind == "i", shape
            np.testing.assert_array_equal(
                betti_numbers(np.asfortranarray(mask * 3), filtration=filtration), expected)
            rev = mask[tuple(slice(None, None, -1) for _ in shape)]
            np.testing.assert_array_equal(betti_numbers(rev, filtration=filtration), expected)

    # Exhaustive 2x2x2 cube (all 256 configurations) against compute_ph.
    for bits in range(256):
        cube = np.array([[(bits >> (4 * z + 2 * y + x)) & 1 for x in range(2)]
                         for y in range(2) for z in range(2)], dtype=bool).reshape(2, 2, 2)
        ph = compute_ph(np.where(cube, 0.0, np.inf), filtration=filtration)
        expected = [np.count_nonzero(ph[:, 0] == dim) for dim in range(3)]
        assert betti_numbers(cube, filtration=filtration).tolist() == expected, bits

    # Word boundaries (63, 64, 65, 129), noncanonical bool bytes, NaN foreground,
    # broadcast strides, and multi-worker slab stitching + label compaction.
    for width in (63, 64, 65, 129):
        m2 = rng.random((18, width)) < 0.5
        ph2 = compute_ph(np.where(m2, 0.0, np.inf), filtration=filtration)
        want2 = [np.count_nonzero(ph2[:, 0] == dim) for dim in range(2)]
        assert betti_numbers(m2, filtration=filtration).tolist() == want2, width
    noncanon = np.array([[0, 2, 255], [128, 0, 7]], dtype=np.uint8).view(bool)
    assert betti_numbers(noncanon, filtration=filtration).tolist() == betti_numbers(
        noncanon != 0, filtration=filtration).tolist()
    with_nan = np.array([[0.0, np.nan], [0.0, -0.0]])
    assert betti_numbers(with_nan, filtration=filtration).tolist() == [1, 0]
    bcast = np.broadcast_to(np.array([True, False, True]), (5, 3))
    assert betti_numbers(bcast, filtration=filtration).tolist() == [2, 0]

    big2 = rng.random((520, 520)) < 0.5
    want_big2 = betti_numbers(big2, filtration=filtration, n_threads=1)
    for nt in (2, 3, 0):
        np.testing.assert_array_equal(
            betti_numbers(big2, filtration=filtration, n_threads=nt), want_big2)

    big3 = rng.random((66, 65, 67)) < 0.5
    ph_big3 = compute_ph(np.where(big3, 0.0, np.inf), filtration=filtration)
    want_big3 = [np.count_nonzero(ph_big3[:, 0] == dim) for dim in range(3)]
    for nt in (1, 2, 3, 0):
        assert betti_numbers(big3, filtration=filtration, n_threads=nt).tolist() == want_big3

    diagonal = np.eye(3)
    assert betti_numbers(diagonal).tolist() == [1, 0]
    assert betti_numbers(diagonal, filtration="V").tolist() == [3, 0]


def test_compute_ph_batch_is_a_loop():
    rng = np.random.default_rng(4)
    arrays = [rng.random(shape) for shape in [(8, 9), (20,), (5, 6, 7), (3, 4, 3, 4)] * 5]
    stack = rng.random((6, 7, 8))
    for options in ({}, dict(n_jobs=1), dict(n_jobs=3), dict(n_jobs=2, n_threads=2)):
        for settings in ({}, dict(maxdim=1, filtration="T"), dict(maxdim=1, representatives=True)):
            expected = [compute_ph(a, **settings) for a in arrays]
            for given in (arrays, iter(arrays)):
                result = compute_ph_batch(given, **settings, **options)
                assert isinstance(result, list) and len(result) == len(expected)
                for got, want in zip(result, expected):
                    if "representatives" in settings:
                        assert got[1] == want[1]
                        got, want = got[0], want[0]
                    np.testing.assert_array_equal(got, want)
        for got, image in zip(compute_ph_batch(stack, **options), stack):
            np.testing.assert_array_equal(got, compute_ph(image))
        assert compute_ph_batch([], **options) == []


def test_compute_ph_batch_passes_errors_and_takes_few_arrays_ahead():
    good = np.zeros((3, 3))
    with pytest.raises(ValueError, match="NaN"):
        compute_ph_batch([good, np.full((3, 3), np.nan)] + [good] * 20, n_jobs=2)
    with pytest.raises(ValueError, match="n_jobs"):
        compute_ph_batch([good], n_jobs=0)
    taken = []

    def arrays():
        for i in range(50):
            taken.append(i)
            yield np.full((3, 3), np.nan if i == 0 else 0.0)

    with pytest.raises(ValueError):
        compute_ph_batch(arrays(), n_jobs=2)
    assert len(taken) <= 6
