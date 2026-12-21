import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

torch = pytest.importorskip("torch")

import cripser
from cripser.torch import TopologicalLoss, compute_ph_batch


def test_torch_namespace_is_lazy_and_does_not_require_pot():
    subprocess.run([sys.executable, "-c", """
import sys
import cripser
assert "torch" not in sys.modules
api = cripser.torch
import cripser.torch
assert "ot" not in sys.modules
assert api.compute_ph is api.compute_ph_torch is cripser.compute_ph_torch
assert api.finite_lifetimes is cripser.finite_lifetimes
assert api.persistence_image is cripser.persistence_image
"""], check=True)


@pytest.mark.parametrize("shape, options", [
    ((2, 8), dict(filtration="T", periodic=True, maxdim=0)),
    ((3, 4, 5), dict(top_dim=True, embedded=True, location="none")),
    ((2, 3, 4, 5), dict(filtration="T", periodic=(True, False, False), coeff=3, critical=False)),
    ((2, 3, 3, 3, 3), dict(maxdim=2, coeff=5)),
])
def test_batch_matches_independent_diagrams_and_gradients(shape, options):
    x = torch.rand((*shape, 2), dtype=torch.double, generator=torch.Generator().manual_seed(32))
    x = x[..., 0].requires_grad_()  # Strided within each map.
    expected = [cripser.torch.compute_ph(p, **options) for p in x]
    gradients = [torch.arange(ph.numel(), dtype=ph.dtype).reshape_as(ph) for ph in expected]
    expected_grad, = torch.autograd.grad(expected, x, gradients)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for executor in (None, pool):
            tables = compute_ph_batch(x, spatial_dims=x.ndim - 1, executor=executor, **options)
            assert isinstance(tables, list) and len(tables) == len(x)
            assert all(torch.equal(a, b) for a, b in zip(tables, expected))
            assert torch.equal(torch.autograd.grad(tables, x, gradients)[0], expected_grad)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_batch_ragged_tables_and_partial_backward(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    x = torch.tensor([[[0., 1.], [1., 0.]], [[0., 0.], [0., 0.]]],
                     device=device, requires_grad=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = compute_ph_batch(x, executor=pool)
    assert first.shape == (2, 9) and second.shape == (1, 9)
    assert first.device == second.device == x.device
    first[:, 1].sum().backward()
    assert torch.equal(x.grad[0], torch.eye(2, device=device))
    assert not x.grad[1].any()


def test_batch_shape_and_worker_validation():
    assert compute_ph_batch(torch.empty(0, 3, 4)) == []
    for shape in [(3, 4), (2, 1, 3, 4)]:
        with pytest.raises(ValueError, match="batch axis"):
            compute_ph_batch(torch.ones(shape))
    with pytest.raises(ValueError, match="nonempty"):
        compute_ph_batch(torch.empty(3, 0, 4))
    with pytest.raises(TypeError, match="floating point"):
        compute_ph_batch(torch.ones(1, 2, 3, dtype=torch.int32))
    x = torch.ones(2, 3, 4)
    for dims in [True, 0, 2.0, 5]:
        with pytest.raises(ValueError, match="spatial_dims"):
            compute_ph_batch(x, spatial_dims=dims)
    with pytest.raises(ValueError, match="n_threads"):
        compute_ph_batch(x, n_threads=-1)
    with pytest.raises(TypeError, match="executor"):
        compute_ph_batch(x, executor=object())


@pytest.mark.parametrize("filtration", ["V", "T"])
def test_foreground_components_and_gradients(filtration):
    p = torch.tensor([[0.9, 0.1, 0.5], [0.7, 0.2, 0.6]], dtype=torch.double,
                     requires_grad=True)
    loss = TopologicalLoss(filtration=filtration)
    # The global peak persists to probability 0, the second peak merges at .2.
    value = loss(p)
    assert value.item() == pytest.approx((1 - 0.9)**2 + (0.6 - 0.2)**2)
    value.backward()
    torch.testing.assert_close(p.grad, p.new_tensor([[-0.2, 0, 0], [0, -0.8, 0.8]]))
    assert torch.autograd.gradcheck(loss, (p,))


def test_default_connects_diagonals_and_counts_essential_component():
    p = torch.eye(2)
    assert TopologicalLoss()(p).item() == 0
    assert TopologicalLoss(filtration="V")(p).item() == 1
    assert TopologicalLoss((2, 0), "V")(p).item() == 0
    assert TopologicalLoss((0, 0))(p).item() == 1


@pytest.mark.parametrize("spatial_dims", [2, 3])
def test_hole_or_void_and_ignored_higher_dimensions(spatial_dims):
    p = torch.ones((3,) * spatial_dims)
    center = (1,) * spatial_dims
    p[center] = 0.25
    p.requires_grad_()
    target = (1, 1) if spatial_dims == 2 else (1, 0, 1)
    loss = TopologicalLoss(target, spatial_dims=spatial_dims)(p)
    assert loss.item() == pytest.approx(0.25**2)
    loss.backward()
    assert p.grad[center].item() == pytest.approx(0.5)
    assert TopologicalLoss((1,), spatial_dims=spatial_dims)(p).item() == 0
    closed = TopologicalLoss(target[:-1] + (0,), spatial_dims=spatial_dims)
    assert closed(p).item() == pytest.approx(0.75**2)


def test_missing_target_bars_and_zero_foreground():
    p = torch.zeros(3, 4, requires_grad=True)
    loss = TopologicalLoss((2, 1))(p)
    assert loss.item() == 3
    loss.backward()
    # Only the essential H0 bar exists. The missing bars are constant penalties.
    assert p.grad.sum().item() == -2
    assert p.grad.count_nonzero().item() == 1


@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
@pytest.mark.parametrize("shape", [(1, 1), (3, 1, 1), (2, 3, 1, 1), (2, 3, 1, 1, 1)])
def test_independent_batch_and_channel_maps(shape, reduction):
    dims = 3 if len(shape) == 5 else 2
    p = torch.rand(shape).transpose(0, 1) if len(shape) > 3 else torch.rand(shape)
    p.requires_grad_()
    value = TopologicalLoss(spatial_dims=dims, reduction=reduction)(p)
    expected = (1 - p).square().reshape(p.shape[:-dims])
    if reduction != "none":
        expected = expected.mean() if reduction == "mean" else expected.sum()
    torch.testing.assert_close(value, expected)
    value.sum().backward()
    divisor = p.numel() if reduction == "mean" else 1
    torch.testing.assert_close(p.grad, 2 * (p - 1) / divisor)


@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_empty_batch_allows_backward(reduction):
    p = torch.empty(0, 1, 4, 5, requires_grad=True)
    value = TopologicalLoss(reduction=reduction)(p)
    assert value.shape == ((0, 1) if reduction == "none" else ())
    assert value.sum().item() == 0
    value.sum().backward()
    assert p.grad.shape == p.shape


def test_executor_preserves_map_order_and_gradients():
    image = torch.tensor([[0.9, 0.1, 0.5], [0.7, 0.2, 0.6]], dtype=torch.double)
    scale = torch.arange(1, 7).reshape(2, 3, 1, 1) / 6
    p = (scale * image).transpose(0, 1).transpose(-1, -2).requires_grad_()
    loss = TopologicalLoss(reduction="none")
    expected = torch.stack([loss(m) for batch in p for m in batch]).reshape(3, 2)
    with ThreadPoolExecutor(max_workers=2) as pool:
        actual = loss(p, executor=pool)
        assert pool.submit(int, 1).result() == 1  # The caller still owns the pool.
    assert torch.equal(actual, expected)
    weights = torch.arange(1, 7, dtype=p.dtype).reshape(3, 2)
    assert torch.equal(torch.autograd.grad(actual, p, weights)[0],
                       torch.autograd.grad(expected, p, weights)[0])


@pytest.mark.parametrize("context", [torch.no_grad, torch.inference_mode])
def test_inference_skips_endpoint_indices(context, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("inference should skip backward bookkeeping")

    original = TopologicalLoss._map_loss

    def check_mode(*args, **kwargs):
        assert not torch.is_grad_enabled()
        assert torch.is_inference_mode_enabled() == (context is torch.inference_mode)
        return original(*args, **kwargs)

    monkeypatch.setattr(TopologicalLoss, "_map_loss", check_mode)
    monkeypatch.setattr(cripser.torch_utils, "_endpoint_indices", unexpected)
    p = torch.rand(3, 4, 5, requires_grad=True)
    loss = TopologicalLoss(reduction="none")
    with ThreadPoolExecutor(max_workers=2) as pool, context():
        assert not cripser.torch.compute_ph(p).requires_grad
        serial = compute_ph_batch(p)
        parallel = compute_ph_batch(p, executor=pool)
        assert all(not ph.requires_grad for ph in serial + parallel)
        assert all(torch.equal(a, b) for a, b in zip(serial, parallel))
        values = loss(p, executor=pool)
        assert not values.requires_grad
        assert torch.equal(values, loss(p))


def test_thread_defaults_and_overrides(monkeypatch):
    calls = []
    original = cripser.torch_utils.compute_ph

    def record(*args, **kwargs):
        calls.append(kwargs.get("n_threads", 0))
        return original(*args, **kwargs)

    monkeypatch.setattr(cripser.torch_utils, "compute_ph", record)
    p = torch.rand(2, 3, 4)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for n, executor, expected in [(None, None, 0), (None, pool, 1), (0, pool, 0),
                                      (2, None, 2), (2, pool, 2)]:
            calls.clear()
            TopologicalLoss(n_threads=n)(p, executor=executor)
            assert calls == [expected, expected]
            calls.clear()
            compute_ph_batch(p, n_threads=n, executor=executor)
            assert calls == [expected, expected]


@pytest.mark.parametrize("target", [(), (1, 0, 0), (-1,), (1, 0.5), (True,)])
def test_invalid_betti_targets(target):
    with pytest.raises(ValueError, match="target_betti"):
        TopologicalLoss(target)


def test_invalid_arguments():
    with pytest.raises(ValueError, match="reduction"):
        TopologicalLoss(reduction="median")
    for n in (-1, True, False, 1.5):
        with pytest.raises(ValueError, match="n_threads"):
            TopologicalLoss(n_threads=n)
    with pytest.raises(TypeError, match="executor"):
        TopologicalLoss()(torch.ones(2, 2), executor=object())
    with pytest.raises(ValueError, match="filtration"):
        TopologicalLoss(filtration="X")
    with pytest.raises(ValueError, match="spatial_dims"):
        TopologicalLoss(spatial_dims=1)
    with pytest.raises(ValueError, match="spatial_dims"):
        TopologicalLoss(spatial_dims=3)(torch.ones(2, 2))
    with pytest.raises(ValueError, match="nonempty"):
        TopologicalLoss()(torch.empty(2, 0))
    with pytest.raises(TypeError, match="floating point"):
        TopologicalLoss()(torch.ones(2, 2, dtype=torch.long))
    for value in [-0.1, 1.1, float("nan"), float("inf")]:
        with pytest.raises(ValueError, match="probabilities"):
            TopologicalLoss()(torch.tensor([[value]]))
