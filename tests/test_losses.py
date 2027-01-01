# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""The losses of cripser.torch with a target for each map, landscapes and lifetimes."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import cripser
from cripser import datasets
from helpers import torch_devices

torch = pytest.importorskip("torch")
from cripser.torch import (  # noqa: E402
    LandscapeLoss, TopologicalLoss, TotalPersistenceLoss, WassersteinLoss, betti_numbers,
)


def _masks(*pictures):
    return torch.stack([torch.tensor([[c == "#" for c in row] for row in p.split()])
                        for p in pictures])


TWO_RINGS = """
.......
.###...
.#.###.
.###.#.
...###.
......."""
RING_AND_POINTS = """
.###..#
.#.#.#.
.###...
.......
#......
......."""
EMPTY = "\n" + ".......\n" * 6
MASKS = _masks(TWO_RINGS, RING_AND_POINTS, EMPTY)


# ---- Betti numbers ----

def test_betti_numbers_of_masks():
    assert betti_numbers(MASKS).tolist() == [[1, 2], [3, 1], [0, 0]]
    assert betti_numbers(MASKS, filtration="V").tolist() == [[1, 2], [4, 1], [0, 0]]
    for masks in (MASKS.float(), MASKS.long(), MASKS.to(torch.uint8)):
        assert torch.equal(betti_numbers(masks), betti_numbers(MASKS))
    grid = MASKS[:2].reshape(2, 1, 6, 7).expand(2, 3, 6, 7)
    with ThreadPoolExecutor(2) as pool:
        for executor in (None, pool):
            counts = betti_numbers(grid, executor=executor)
            assert counts.shape == (2, 3, 2) and counts.dtype == torch.int64
            assert counts[1].tolist() == [[3, 1]] * 3
    assert betti_numbers(MASKS[0]).tolist() == [1, 2]
    assert betti_numbers(MASKS[:0]).shape == (0, 2)
    # Passing boolean tensors through DLPack must not disable PyTorch storage resizing.
    resizable = torch.ones((2, 3, 3), dtype=torch.bool)
    assert betti_numbers(resizable).tolist() == [[1, 0], [1, 0]]
    resizable.resize_(64)
    assert resizable.numel() == 64
    assert cripser._cripser.bettiNumbers(
        np.empty((0, 2, 2), dtype=np.uint8), maxdim=2**31 - 1).shape == (0, 2)
    with pytest.raises(ValueError, match="filtration"):
        betti_numbers(MASKS[:0], filtration="X")


def test_betti_numbers_of_volumes():
    shell = datasets.sphere((12, 12, 12), radius=4) < 1
    torus = datasets.torus((20, 20, 10), major_radius=6, minor_radius=2) < 0.9
    assert betti_numbers(torch.tensor(shell), spatial_dims=3).tolist() == [1, 0, 1]
    assert betti_numbers(torch.tensor(torus), spatial_dims=3).tolist() == [1, 2, 1]


def test_betti_numbers_reject_other_input():
    for masks, error, message in [
        (torch.tensor([[0.0, 0.5]]), ValueError, "0 and 1"), (torch.tensor([[0, 2]]), ValueError, "0 and 1"),
        (torch.tensor([[float("nan"), 1]]), ValueError, "0 and 1"), (torch.ones(3) > 0, ValueError, "axes"),
        (torch.ones(2, 0) > 0, ValueError, "nonempty"), (np.ones((2, 2), bool), TypeError, "tensor"),
    ]:
        with pytest.raises(error, match=message):
            betti_numbers(masks)


# ---- A target for each map ----

@pytest.mark.parametrize("filtration, channels", [("V", False), ("T", True)])
def test_topological_loss_with_a_target_for_each_map(filtration, channels):
    p = torch.rand((3, 6, 7), dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    masks = MASKS
    if channels:
        p, masks = p[:, None], masks[:, None]
    p.requires_grad_()
    loss = TopologicalLoss((0, 0), filtration, reduction="none")
    counts = betti_numbers(masks, filtration=filtration)
    expected = torch.stack([TopologicalLoss(tuple(k), filtration)(x) for k, x in zip(
        counts.reshape(3, 2).tolist(), p.reshape(3, 6, 7))]).reshape(p.shape[:-2])
    gradient, = torch.autograd.grad(expected.sum(), p)
    assert gradient.abs().max() > 0
    with ThreadPoolExecutor(2) as pool:
        for executor in (None, pool):
            for options in (dict(target=masks), dict(target=masks.float()),
                            dict(target_betti=counts), dict(target_betti=counts.tolist())):
                value = loss(p, **options, executor=executor)
                torch.testing.assert_close(value, expected)
                torch.testing.assert_close(torch.autograd.grad(value.sum(), p)[0], gradient)
    torch.testing.assert_close(TopologicalLoss(filtration=filtration)(p, masks), expected.mean())


def test_topological_loss_vanishes_at_its_target():
    assert TopologicalLoss()(MASKS.double(), MASKS).item() == 0
    ball = torch.tensor(datasets.sphere((9, 9, 9), radius=3) < 1)
    assert TopologicalLoss(spatial_dims=3)(ball.double(), ball).item() == 0
    assert TopologicalLoss()(MASKS[:0].double(), MASKS[:0]).item() == 0


def test_degree_weights():
    p = torch.rand((2, 9, 9), dtype=torch.float64, generator=torch.Generator().manual_seed(2))
    target = torch.tensor([[2, 1], [1, 30]])
    h0 = TopologicalLoss(degree_weights=(1, 0))(p, target_betti=target)
    h1 = TopologicalLoss(degree_weights=(0, 1))(p, target_betti=target)
    assert min(h0, h1) > 0
    both = TopologicalLoss(degree_weights=(0.5, 3))(p, target_betti=target)
    torch.testing.assert_close(both, 0.5 * h0 + 3 * h1)
    torch.testing.assert_close(TopologicalLoss()(p, target_betti=target), h0 + h1)
    for loss in (TopologicalLoss(degree_weights=(1,))(p, target_betti=target),
                 TopologicalLoss()(p, target_betti=target[:, :1])):
        torch.testing.assert_close(loss, h0)


def test_ignored_degrees_are_not_computed(monkeypatch):
    from cripser import torch as api

    degrees = []
    for name in ("compute_ph", "_betti_numbers"):
        def spy(*args, original=getattr(api, name), **kwargs):
            degrees.append(kwargs["maxdim"])
            return original(*args, **kwargs)
        monkeypatch.setattr(api, name, spy)
    ball = torch.tensor(datasets.sphere((7, 7, 7), radius=2) < 1)
    p = torch.rand(ball.shape, generator=torch.Generator().manual_seed(7))
    for weights, highest in (((1, 0, 0), 0), ((1,), 0), ((0, 1, 0), 1), (None, 2)):
        TopologicalLoss(spatial_dims=3, degree_weights=weights)(p, ball)
        assert degrees == [highest] * 2
        degrees.clear()
    assert TopologicalLoss(spatial_dims=3, degree_weights=(0, 0))(p, ball).item() == 0


def test_invalid_targets():
    for options, message in [
        (dict(target=MASKS[:2]), "same shape"), (dict(target=MASKS[:, None]), "same shape"),
        (dict(target=MASKS, target_betti=[[1, 0]] * 3), "either"), (dict(target=0.5 * MASKS), "0 and 1"),
        *((dict(target_betti=counts), "target_betti") for counts in (
            [1, 0], [[1, 0, 0]] * 3, [[-1, 0]] * 3, [[1.0, 0]] * 3, 1)),
    ]:
        with pytest.raises(ValueError, match=message):
            TopologicalLoss()(MASKS.float(), **options)
    for weights in ((), (1, 1, 1), (-1, 1), (1, float("nan")), (float("inf"),)):
        with pytest.raises(ValueError, match="degree_weights"):
            TopologicalLoss(degree_weights=weights)


# ---- Landscapes and lifetimes ----

@pytest.mark.parametrize("dims, superlevel", [(None, False), ((1,), True), ((1, 0), True)])
def test_landscape_loss_is_a_distance_of_landscapes(dims, superlevel):
    x, y = (torch.tensor(datasets.gaussian_random_field((2, 14, 15), sigma=1, seed=s),
                         requires_grad=True) for s in (1, 2))
    low, high = -1.5, 1.0
    loss = LandscapeLoss((low, high), superlevel=superlevel, homology_dims=dims,
                         n_layers=6, n_bins=50, reduction="none")
    value = loss(x, y)
    sign = -1 if superlevel else 1
    limits = (-high, -low) if superlevel else (low, high)
    expected = []
    for a, b in zip(x.detach().numpy(), y.detach().numpy()):
        # The infinite interval ends at the end of the range.
        tables = [cripser.compute_ph(np.clip(sign * v, *limits), maxdim=1) for v in (a, b)]
        for table in tables:
            table[np.isinf(table[:, 2]), 2] = limits[1]
        u, v = (cripser.persistence_landscape(
            t, homology_dims=(0, 1) if dims is None else dims, value_range=limits, n_layers=6,
            n_bins=50, dtype=np.float64) for t in tables)
        expected.append(12 * np.sum((u - v) ** 2) / 50 / (high - low) ** 2)
    np.testing.assert_allclose(value.detach(), expected, rtol=1e-10)
    value.sum().backward()
    assert x.grad.abs().max() > 0 and y.grad.abs().max() > 0
    assert loss(x, x).abs().max() == 0


def test_landscape_loss_counts_a_missing_interval_once():
    # One long H1 interval against none, in units of the range.
    ring = 10 * (1 - MASKS[:1].double())
    ring[0, 2, 2] = 0  # fills one of the two holes
    flat = torch.zeros_like(ring)
    for scaled in (ring, 3 * ring - 7):  # The second is clipped to the range at both ends.
        value = LandscapeLoss((0, 10), homology_dims=(1,))(scaled, flat)
        assert value.item() == pytest.approx(1, abs=0.01)


def test_landscape_loss_has_gradients_at_the_ends_of_the_range():
    # The ring has the first value of the range and its hole the last. PyTorch 2.14
    # and later give such values no gradient in clamp.
    for dtype in (torch.float16, torch.float32, torch.float64):
        for superlevel in (False, True):
            ring = torch.zeros(3, 3, dtype=dtype)
            ring[1, 1] = 0.1
            x = (0.1 - ring if superlevel else ring).requires_grad_()
            loss = LandscapeLoss((0, 0.1), "T", superlevel=superlevel)
            loss(x, x.detach()[0, 0].expand(3, 3)).backward()
            gradient = x.grad * (-1 if superlevel else 1)
            assert gradient[1, 1] > 1 and gradient.min() < -1, (dtype, superlevel)


def test_landscape_loss_clips_infinite_values():
    x = torch.tensor([[-np.inf, 0.5, np.inf], [0.5, 0.5, 0.5]], requires_grad=True)
    loss = LandscapeLoss()(x, torch.zeros(2, 3))
    assert loss.item() == 0
    loss.backward()
    assert torch.isfinite(x.grad).all()


def test_landscape_loss_takes_masks():
    p = torch.rand(MASKS.shape, generator=torch.Generator().manual_seed(6))
    loss = LandscapeLoss(filtration="T", superlevel=True)
    for masks in (MASKS, MASKS.long()):
        assert loss(p, masks) == loss(p, MASKS.float()) > 0
    assert loss(MASKS.float(), MASKS) == 0


@pytest.mark.parametrize("p, q, dims, superlevel", [
    (2, 2, None, False), (1, np.inf, (1,), True), (3, 1, (1, 0), True)])
def test_wasserstein_loss_is_a_distance_of_diagrams(p, q, dims, superlevel):
    pytest.importorskip("ot")
    x, y = (torch.tensor(datasets.gaussian_random_field((2, 12, 13), sigma=1, seed=s),
                         requires_grad=True) for s in (1, 2))
    low, high = -1.5, 1.0
    loss = WassersteinLoss((low, high), superlevel=superlevel, homology_dims=dims, p=p, q=q,
                           reduction="none")
    value = loss(x, y)
    expected = []
    for a, b in zip(x.detach().numpy(), y.detach().numpy()):
        # In units of the range, and 0 at the value that enters first.
        units = [(high - v if superlevel else v - low) / (high - low) for v in (a, b)]
        tables = [cripser.compute_ph(np.clip(v, 0, 1), maxdim=1) for v in units]
        for table in tables:
            table[np.isinf(table[:, 2]), 2] = 1
        expected.append(sum(cripser.wasserstein_distance(
            *tables, dim=k, p=p, q=q, return_pth_power=True).item() for k in dims or (0, 1)))
    np.testing.assert_allclose(value.detach(), expected, rtol=1e-9)
    value.sum().backward()
    assert x.grad.abs().max() > 0 and y.grad.abs().max() > 0
    assert loss(x, x).abs().max() < 1e-20


def test_wasserstein_loss_of_a_missing_interval():
    pytest.importorskip("ot")
    ring = 10 * (1 - MASKS[:1].double())
    ring[0, 2, 2] = 0  # fills one of the two holes
    ring.requires_grad_()
    for p, q in ((2, 2), (1, 1), (2, np.inf)):
        value = WassersteinLoss((0, 10), homology_dims=(1,), p=p, q=q)(ring, torch.zeros_like(ring))
        assert value.item() == pytest.approx(2 ** (p / q - p))
        gradient, = torch.autograd.grad(value, ring)
        assert gradient[0, 3, 4] > 0  # Lowering the hole, at the end of the range, fills it.


def test_wasserstein_loss_reports_a_missing_package(monkeypatch):
    import sys

    monkeypatch.delattr(cripser, "distance", raising=False)
    monkeypatch.setitem(sys.modules, "cripser.distance", None)
    with pytest.raises(ImportError, match="POT"):
        WassersteinLoss()


def test_total_persistence_loss():
    x = torch.tensor(datasets.gaussian_random_field((3, 12, 13), sigma=1, seed=5), requires_grad=True)
    for keep, superlevel, power in (((0, 0), False, 2), ((2, 1), False, 1), ((3,), True, 1.5)):
        value = TotalPersistenceLoss(keep, superlevel=superlevel, power=power, reduction="none")(x)
        for entry, image in zip(value.tolist(), x.detach().numpy()):
            ph = cripser.compute_ph(-image if superlevel else image)
            ph = ph[np.isfinite(ph[:, 2])]
            expected = sum((np.sort(ph[ph[:, 0] == d, 2] - ph[ph[:, 0] == d, 1])[::-1][k:]
                            ** power).sum() for d, k in enumerate(keep))
            assert expected > 0 and entry == pytest.approx(expected)
    assert TotalPersistenceLoss((99, 99))(x).item() == 0


def test_total_persistence_loss_leaves_out_infinite_births():
    x = torch.tensor([[-np.inf, 1.0, -np.inf], [1.0, 1.0, 1.0], [0.5, 2.0, 0.0]],
                     dtype=torch.float64, requires_grad=True)
    value = TotalPersistenceLoss((0, 0), power=1)(x)
    value.backward()
    assert value.item() == 1.5 and torch.isfinite(x.grad).all()


def _wasserstein(**options):
    pytest.importorskip("ot")
    return WassersteinLoss(**options)


LOSSES = pytest.mark.parametrize("make, inputs", [
    (lambda **k: TopologicalLoss((2, 1), **k), 1), (lambda **k: LandscapeLoss(**k), 2),
    (_wasserstein, 2), (lambda **k: TotalPersistenceLoss((1, 0), **k), 1),
], ids=["topological", "landscape", "wasserstein", "total persistence"])


@LOSSES
@pytest.mark.parametrize("spatial_dims", [2, 3])
def test_batches_reductions_and_gradients(make, inputs, spatial_dims):
    generator = torch.Generator().manual_seed(3)
    shape = (2, 3, *(5, 6, 4)[:spatial_dims])
    x, y = (torch.rand((*shape, 2), dtype=torch.float64, generator=generator)[..., 0] for _ in range(2))
    x.requires_grad_()  # strided within each map
    args = (x, y)[:inputs]
    options = dict(spatial_dims=spatial_dims)
    each = make(reduction="none", **options)(*args)
    assert each.shape == (2, 3) and each.min() > 0
    for i, j in np.ndindex(2, 3):
        torch.testing.assert_close(make(**options)(*(a[i, j] for a in args)), each[i, j])
    torch.testing.assert_close(make(**options)(*args), each.mean())
    torch.testing.assert_close(make(reduction="sum", **options)(*args), each.sum())
    gradient, = torch.autograd.grad(each.sum(), x)
    with ThreadPoolExecutor(3) as pool:
        pooled = make(reduction="none", **options)(*args, executor=pool)
        assert pool.submit(int, 1).result() == 1  # The caller still owns the pool.
    assert torch.equal(pooled, each)
    assert torch.equal(torch.autograd.grad(pooled.sum(), x)[0], gradient)
    one = (x[:1, :1].detach().requires_grad_(), *(a[:1, :1] for a in args[1:]))
    assert torch.autograd.gradcheck(make(**options), one, eps=1e-7, atol=1e-5)


@LOSSES
def test_types_and_devices(make, inputs):
    generator = torch.Generator().manual_seed(4)
    x, y = (torch.randint(0, 17, (2, 9, 9), generator=generator) / 16 for _ in range(2))
    expected = make()(*(x.double(), y.double())[:inputs])
    for device in torch_devices():
        for dtype in (torch.float16, torch.float32, torch.float64)[:2 if device == "mps" else 3]:
            z = x.to(device=device, dtype=dtype, copy=True).requires_grad_()
            value = make()(*(z, y.to(z))[:inputs])
            assert value.dtype == torch.promote_types(dtype, torch.float32) and value.device == z.device
            assert value.item() == pytest.approx(expected.item(), rel=1e-5)
            value.backward()
            assert z.grad.dtype == dtype and torch.isfinite(z.grad).all() and z.grad.abs().max() > 0


@LOSSES
def test_empty_batches(make, inputs):
    for reduction, shape in (("mean", ()), ("sum", ()), ("none", (0, 2))):
        args = [torch.empty(0, 2, 4, 5, requires_grad=True) for _ in range(inputs)]
        value = make(reduction=reduction)(*args)
        assert value.shape == shape and value.sum().item() == 0
        assert len(torch.autograd.grad(value.sum(), args)) == inputs


def test_losses_show_their_settings():
    text = repr(LandscapeLoss((0, 5), "T", superlevel=True))
    assert "value_range=(0.0, 5.0)" in text and "filtration='T'" in text and "training" not in text


def test_invalid_arguments():
    x = torch.rand(2, 4, 4)
    for call, message in [
        (lambda: LandscapeLoss((1, 1)), "value_range"), (lambda: LandscapeLoss((0, np.inf)), "value_range"),
        (lambda: LandscapeLoss(homology_dims=(2,)), "homology_dims"),
        (lambda: LandscapeLoss(homology_dims=(1, 1)), "homology_dims"),
        (lambda: LandscapeLoss(n_layers=0), "n_layers"), (lambda: LandscapeLoss(n_bins=1.5), "n_bins"),
        (lambda: LandscapeLoss((0, 1.7e308)), "value_range"), (lambda: LandscapeLoss()(x, x[:1]), "same shape"),
        (lambda: WassersteinLoss((1, 0)), "value_range"), (lambda: WassersteinLoss(p=0.5), "p must"),
        (lambda: WassersteinLoss(p=np.inf), "p must"), (lambda: WassersteinLoss(q=0), "q must"),
        (lambda: TotalPersistenceLoss((0, 0, 0)), "keep"), (lambda: TotalPersistenceLoss((-1,)), "keep"),
        (lambda: TotalPersistenceLoss(power=0.5), "power"),
        (lambda: TotalPersistenceLoss(spatial_dims=3)(x[0]), "spatial_dims"),
        (lambda: TotalPersistenceLoss()(x * np.nan), "NaN"),
    ]:
        with pytest.raises(ValueError, match=message):
            call()
