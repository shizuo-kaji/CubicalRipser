import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ot")

from cripser import wasserstein_distance

def test_wasserstein_distance_accepts_compute_ph_and_dim():
    # [dim, birth, death, ...] with 9 columns, matching compute_ph output format.
    x = torch.tensor(
        [
            [0.0, 0.1, 0.8, 0, 0, 0, 0, 0, 0],
            [1.0, 0.5, 1.4, 0, 0, 0, 0, 0, 0],
            [1.0, 0.6, float("inf"), 0, 0, 0, 0, 0, 0],  # dropped as non-finite pair
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    y = torch.tensor(
        [
            [0.0, 0.2, 0.7, 0, 0, 0, 0, 0, 0],
            [1.0, 0.4, 1.2, 0, 0, 0, 0, 0, 0],
            [1.0, 0.9, 1.7, 0, 0, 0, 0, 0, 0],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )

    dist = wasserstein_distance(x, y, dim=1)
    assert dist.ndim == 0
    assert torch.isfinite(dist)
    dist.backward()

    assert x.grad is not None
    assert y.grad is not None
    # dim=0 row in x is not selected
    assert torch.allclose(x.grad[0, 1:3], torch.zeros_like(x.grad[0, 1:3]))
    # selected finite dim=1 row participates
    assert torch.linalg.vector_norm(x.grad[1, 1:3]).item() > 0.0
    # dropped infinite row does not participate
    assert torch.allclose(x.grad[2, 1:3], torch.zeros_like(x.grad[2, 1:3]))


def test_wasserstein_distance_diagonal_matching_one_empty_diagram():
    x = torch.tensor([[0.0, 2.0]], dtype=torch.float64)
    y = torch.empty((0, 2), dtype=torch.float64)

    # point-to-diagonal distance for (0,2) under q=2 is sqrt(2)
    d = wasserstein_distance(x, y, p=2.0, q=2.0)
    assert torch.isfinite(d)
    assert torch.allclose(d, x.new_tensor(2.0).sqrt(), atol=1e-6)


def test_wasserstein_distance_both_empty_returns_zero_scalar():
    x = torch.empty((0, 2), dtype=torch.float32)
    y = torch.empty((0, 2), dtype=torch.float32)

    d = wasserstein_distance(x, y, p=2.0, q=2.0)
    assert d.ndim == 0
    assert d.dtype == x.dtype
    assert d.device == x.device
    assert torch.equal(d, torch.zeros((), dtype=x.dtype, device=x.device))


@pytest.mark.parametrize("reverse", [False, True])
def test_large_translated_intervals_match_the_diagonal(reverse):
    x = torch.tensor([[1e8, 1e8 + 1.0]] * 26, dtype=torch.float64, requires_grad=True)
    empty = x.new_empty((0, 2))
    distance = wasserstein_distance(empty, x) if reverse else wasserstein_distance(x, empty)
    torch.testing.assert_close(distance, x.new_tensor(13.0).sqrt())
    distance.backward()
    expected = x.new_tensor([-0.5, 0.5]) / x.new_tensor(13.0).sqrt()
    torch.testing.assert_close(x.grad, expected.expand_as(x))


def test_large_translated_diagrams_match_each_other():
    x = torch.tensor([[1e8, 1e8 + 5.0]] * 26, dtype=torch.float64, requires_grad=True)
    y = (x.detach() + 1.0).requires_grad_()
    distance = wasserstein_distance(x, y)
    expected = x.new_tensor(52.0).sqrt()
    torch.testing.assert_close(distance, expected)
    distance.backward()
    torch.testing.assert_close(x.grad, (-1.0 / expected).expand_as(x))
    torch.testing.assert_close(y.grad, (1.0 / expected).expand_as(y))


def test_identical_diagrams_have_zero_distance_and_zero_subgradient():
    x = torch.tensor([[1.0, 2.0]], requires_grad=True)
    y = x.detach().clone().requires_grad_()
    distance = wasserstein_distance(x, y)
    assert distance.item() == 0.0
    distance.backward()
    torch.testing.assert_close(x.grad, torch.zeros_like(x))
    torch.testing.assert_close(y.grad, torch.zeros_like(y))


@pytest.mark.parametrize("power", [False, True])
def test_fractional_order_at_a_perfect_match(power):
    x = torch.tensor([[1., 2.], [2., 2.]], requires_grad=True)
    y = torch.tensor([[1., 2.]], requires_grad=True)
    distance = wasserstein_distance(x, y, p=0.5, return_pth_power=power)
    distance.backward()
    assert distance.item() == 0
    torch.testing.assert_close(x.grad, torch.zeros_like(x))
    torch.testing.assert_close(y.grad, torch.zeros_like(y))


@pytest.mark.parametrize("q, expected", [(0.5, 4.0), (1.0, 2.0), (float("inf"), 1.0)])
def test_midpoint_cost_and_filtered_gradients(q, expected):
    x = torch.tensor([[1., 3.]], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([[2., float("inf")]], dtype=torch.float32, requires_grad=True)
    cost = wasserstein_distance(x, y, p=3.0, q=q, return_pth_power=True)
    torch.testing.assert_close(cost, x.new_tensor(expected ** 3))
    cost.backward()
    torch.testing.assert_close(y.grad, torch.zeros_like(y))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_half_precision_inputs_return_float32(dtype):
    x = torch.tensor([[0., 3.]], dtype=dtype, requires_grad=True)
    y = torch.tensor([[1., 3.]], dtype=dtype)
    distance = wasserstein_distance(x, y)
    torch.testing.assert_close(distance, torch.tensor(1.0, dtype=torch.float32))
    distance.backward()
    torch.testing.assert_close(x.grad, x.new_tensor([[-1., 0.]]))


def test_infinite_wasserstein_order_is_rejected():
    x = torch.tensor([[0., 2.]])
    with pytest.raises(ValueError, match="positive and finite"):
        wasserstein_distance(x, x, p=float("inf"))
