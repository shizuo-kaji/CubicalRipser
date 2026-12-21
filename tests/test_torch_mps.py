from concurrent.futures import ThreadPoolExecutor

import pytest

torch = pytest.importorskip("torch")

from cripser.torch import TopologicalLoss, compute_ph, compute_ph_batch
from cripser.torch_utils import _check_mps_shape


def test_mps_coordinate_limit_without_allocation():
    # The last zero-based index, not the axis length, must fit in float32.
    _check_mps_shape((2, 2**24 + 1))
    with pytest.raises(ValueError, match="coordinates"):
        _check_mps_shape((2, 2**24 + 2))


@pytest.fixture(params=[torch.float32, torch.float16])
def images(request):
    if not hasattr(torch.backends, "mps") or not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    # A ring and a constant image. All values are exactly representable in fp16.
    cpu = torch.full((2, 3, 3), 0.5, dtype=request.param)
    cpu[0].fill_(0.75)
    cpu[0, 1, 1] = 0.125
    mps = cpu.to("mps")
    return cpu.requires_grad_(), mps.requires_grad_()


@pytest.fixture(params=["serial", "pool"])
def executor(request):
    if request.param == "serial":
        yield None
    else:
        with ThreadPoolExecutor(max_workers=2) as pool:
            yield pool


def _compare(images, expected, actual):
    cpu, mps = images
    assert len(expected) == len(actual)
    for reference, result in zip(expected, actual):
        assert result.device == mps.device and result.dtype == torch.float32
        assert torch.equal(result.detach().cpu(), reference.detach().float())
    # Supply finite gradients directly, even for infinite endpoints.
    torch.autograd.backward(expected, [torch.ones_like(t) for t in expected])
    torch.autograd.backward(actual, [torch.ones_like(t) for t in actual])
    assert cpu.grad.count_nonzero() > 0
    assert mps.grad.device == mps.device and mps.grad.dtype == mps.dtype
    assert torch.equal(mps.grad.cpu(), cpu.grad)


def test_mps_embedded_ph(images):
    cpu, mps = images
    expected = compute_ph(cpu[0], filtration="T", embedded=True)
    actual = compute_ph(mps[0], filtration="T", embedded=True)
    assert torch.isneginf(actual.detach().cpu()[:, 1]).any()
    _compare(images, [expected], [actual])


def test_mps_batch(images, executor):
    cpu, mps = images
    expected = compute_ph_batch(-cpu)
    actual = compute_ph_batch(-mps, executor=executor)
    assert [len(t) for t in actual] == [2, 1]
    _compare(images, expected, actual)


def test_mps_topological_loss(images, executor):
    cpu, mps = images
    loss = TopologicalLoss(reduction="none")
    _compare(images, [loss(cpu)], [loss(mps, executor=executor)])
