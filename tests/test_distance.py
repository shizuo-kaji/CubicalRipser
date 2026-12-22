import itertools
from fractions import Fraction

import numpy as np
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


def test_wasserstein_distance_both_empty_returns_zero_scalar():
    x = torch.empty((0, 2), dtype=torch.float32)
    y = torch.empty((0, 2), dtype=torch.float32)

    d = wasserstein_distance(x, y, p=2.0, q=2.0)
    assert d.ndim == 0
    assert d.dtype == x.dtype
    assert d.device == x.device
    assert torch.equal(d, torch.zeros((), dtype=x.dtype, device=x.device))


def test_python_float_sequences_preserve_translated_intervals():
    x = [[1e8, 1e8 + 3.0]]
    y = ((1e8 + 1.0, 1e8 + 4.0),)
    expected = torch.tensor(2.0, dtype=torch.float64).sqrt()
    torch.testing.assert_close(wasserstein_distance(x, y), expected)
    torch.testing.assert_close(wasserstein_distance(np.asarray(x), np.asarray(y)), expected)


def test_numpy_float32_and_tensor_preserve_dtype_and_gradient():
    x = np.array([[0., 3.]], dtype=np.float32)
    y = torch.tensor([[1., 4.]], dtype=torch.float32, requires_grad=True)
    distance = wasserstein_distance(x, y)
    torch.testing.assert_close(distance, y.new_tensor(2.0).sqrt())
    distance.backward()
    torch.testing.assert_close(y.grad, torch.full_like(y, 2 ** -0.5))


def test_empty_python_sequence_keeps_torch_default_dtype():
    other = torch.empty((0, 1))
    torch.testing.assert_close(wasserstein_distance([], other), other.new_zeros(()))


def test_python_sequence_of_bfloat16_scalars():
    x = [[torch.tensor(0., dtype=torch.bfloat16), torch.tensor(3., dtype=torch.bfloat16)]]
    y = torch.tensor([[1., 3.]], dtype=torch.bfloat16)
    torch.testing.assert_close(wasserstein_distance(x, y), torch.tensor(1.0, dtype=torch.float32))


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


@pytest.mark.parametrize("dtype,large,small", [
    (torch.float32, 1e30, 1e-30), (torch.float64, 1e200, 1e-200),
])
@pytest.mark.parametrize("power", [False, True])
def test_empty_diagram_at_extreme_scales(dtype, large, small, power):
    for gap in (large, small):
        x = torch.tensor([[0.0, gap]], dtype=dtype, requires_grad=True)
        empty = x.new_empty((0, 2), requires_grad=True)
        value = wasserstein_distance(empty, x, return_pth_power=power)
        # A single bar has W = |gap| / sqrt(2) and W^2 = gap^2 / 2.
        length = x.detach()[0, 1] / (2.0 ** 0.5)
        expected = length.square() if power else length
        derivative = x.detach()[0, 1] if power else x.new_tensor(2.0 ** -0.5)
        torch.testing.assert_close(value, expected, atol=0, rtol=1e-6)
        value.backward()
        torch.testing.assert_close(x.grad[0], torch.stack((-derivative, derivative)), atol=0, rtol=1e-6)
        torch.testing.assert_close(empty.grad, torch.empty_like(empty))


@pytest.mark.parametrize("power", [False, True])
def test_empty_diagram_with_mixed_scales_and_fractional_orders(power):
    x = torch.tensor([[0., 1e-300], [0., 1e300], [1., 1.]], dtype=torch.float64, requires_grad=True)
    value = wasserstein_distance(x, x.new_empty((0, 2)), p=0.5, q=0.5, return_pth_power=power)
    # With q=1/2 the midpoint cost is twice the gap.
    expected = 2.0 ** 0.5 * 1e150 if power else 2e300
    gradients = [2.0 ** -0.5 * 1e150, 2.0 ** -0.5 * 1e-150, 0.] if power else [2e300, 2., 0.]
    torch.testing.assert_close(value, x.new_tensor(expected), atol=0, rtol=1e-12)
    value.backward()
    death_grad = x.new_tensor(gradients)
    torch.testing.assert_close(x.grad, torch.stack((-death_grad, death_grad), dim=1), atol=0, rtol=1e-12)


def test_empty_diagram_overflowing_endpoint_difference():
    limit = torch.finfo(torch.float64).max
    x = torch.tensor([[-limit, limit]], dtype=torch.float64, requires_grad=True)
    value = wasserstein_distance(x, x.new_empty((0, 2)), q=float("inf"))
    torch.testing.assert_close(value, x.new_tensor(limit), atol=0, rtol=1e-12)
    value.backward()
    torch.testing.assert_close(x.grad, x.new_tensor([[-0.5, 0.5]]))


@pytest.mark.parametrize("scale", [1e-200, 1e200])
@pytest.mark.parametrize("p", [1.0, 2.0])
@pytest.mark.parametrize("power", [False, True])
def test_extreme_singleton_matching_and_gradients(scale, p, power):
    x = torch.tensor([[0.0, 3 * scale]], dtype=torch.float64, requires_grad=True)
    y = x.new_tensor([[scale, 4 * scale]]).requires_grad_()
    distance = wasserstein_distance(x, y, p=p, return_pth_power=power)
    norm = x.new_tensor(2.0).sqrt() * scale
    torch.testing.assert_close(distance, norm.pow(p) if power else norm, rtol=1e-12, atol=0)
    distance.backward()
    component = 2 * scale if power and p == 2 else 2 ** -0.5
    torch.testing.assert_close(x.grad, torch.full_like(x, -component), rtol=1e-12, atol=0)
    torch.testing.assert_close(y.grad, torch.full_like(y, component), rtol=1e-12, atol=0)


@pytest.mark.parametrize("power", [False, True])
def test_extreme_singletons_can_both_match_the_diagonal(power):
    x = torch.tensor([[1e200, 1e200]], dtype=torch.float64, requires_grad=True)
    y = x.new_tensor([[0.0, 2.0]]).requires_grad_()
    distance = wasserstein_distance(x, y, return_pth_power=power)
    expected = x.new_tensor(2.0)
    torch.testing.assert_close(distance, expected if power else expected.sqrt())
    distance.backward()
    torch.testing.assert_close(x.grad, torch.zeros_like(x))
    factor = 2.0 if power else 2 ** -0.5
    torch.testing.assert_close(y.grad, y.new_tensor([[-factor, factor]]))


def test_empty_diagram_fractional_power_with_unrepresentable_ground_cost():
    order = 1e-307
    x = torch.tensor([[0., 1.]], dtype=torch.float64, requires_grad=True)
    cost = wasserstein_distance(x, x[:0], p=order, q=order, return_pth_power=True)
    # For p=q, the midpoint cost raised to p is 2 * (gap / 2)**p.
    expected = 2.0 ** (1.0 - order)
    torch.testing.assert_close(cost, x.new_tensor(expected))
    cost.backward()
    torch.testing.assert_close(x.grad, x.new_tensor([[-order * expected, order * expected]]),
                               atol=0, rtol=1e-12)


@pytest.mark.parametrize("small, shared", [(1., 1e200), (1e-200, 1.)])
def test_extreme_shared_interval_preserves_the_other_match(small, shared):
    x = torch.tensor([[-small, 4 * small], [shared, 3 * shared]],
                     dtype=torch.float64, requires_grad=True)
    # The rows are reversed to exercise the assignment independently of order.
    y = x.new_tensor([[shared, 3 * shared], [0., 5 * small]]).requires_grad_()
    w = wasserstein_distance(x, y)
    torch.testing.assert_close(w, x.new_tensor(2 ** 0.5 * small), atol=0, rtol=1e-12)
    w.backward()
    component = 2 ** -0.5
    torch.testing.assert_close(x.grad, x.new_tensor([[-component, -component], [0., 0.]]))
    torch.testing.assert_close(y.grad, y.new_tensor([[0., 0.], [component, component]]))


def test_zero_lifetime_outlier_preserves_small_translation():
    x = torch.tensor([[-1e-15, 4e-15], [1e153, 1e153]], dtype=torch.float64)
    y = x.new_tensor([[0., 5e-15]])
    expected = x.new_tensor(2 ** 0.5 * 1e-15)
    for a, b in ((x, y), (y, x)):
        torch.testing.assert_close(wasserstein_distance(a, b), expected, atol=0, rtol=1e-12)


@pytest.mark.parametrize("scale", [2.0 ** -660, 2.0 ** 660])
def test_extreme_scaled_matching_keeps_shared_intervals(scale):
    x = torch.tensor([[0., 100.], [1., 101.]], dtype=torch.float64) * scale
    y = torch.tensor([[1., 101.], [2., 102.]], dtype=torch.float64) * scale
    x.requires_grad_()
    y.requires_grad_()
    value = wasserstein_distance(x, y)
    torch.testing.assert_close(value, x.new_tensor(2.0 * scale), rtol=1e-12, atol=0)
    value.backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, -0.5))
    torch.testing.assert_close(y.grad, torch.full_like(y, 0.5))


def test_unrepresentable_transport_costs_do_not_return_spurious_zero():
    small = 1e-200
    x = [[0., 3e200]] + [[k * small, (k + 24) * small] for k in (0, 1, 2)]
    y = [[1e200, 4e200]] + [[k * small, (k + 24) * small] for k in (0, 9, 10)]
    with pytest.raises(FloatingPointError, match="precision"):
        wasserstein_distance(torch.tensor(x, dtype=torch.float64),
                             torch.tensor(y, dtype=torch.float64), p=1.0)


def test_quadratic_matching_resolves_competing_small_bars():
    tiny, huge = 2.0 ** -660, 2.0 ** 660
    x = torch.tensor([[0., 3 * huge]] + [[k * tiny, (k + 24) * tiny] for k in (0, 1, 2)],
                     dtype=torch.float64, requires_grad=True)
    y = x.new_tensor([[huge, 4 * huge]] + [[k * tiny, (k + 24) * tiny] for k in (10, 0, 9)])
    cost = wasserstein_distance(x, y, return_pth_power=True)
    # The large term overflows. The optimal small bars pair in sorted order,
    # and their derivatives can still be represented in float64.
    assert cost.isposinf()
    cost.backward()
    expected = x.new_tensor([[-2 * huge] * 2, [0.] * 2, [-16 * tiny] * 2, [-16 * tiny] * 2])
    torch.testing.assert_close(x.grad, expected, atol=0, rtol=1e-12)


def test_empty_diagram_gradient_under_torch_func():
    if not hasattr(torch, "func"):
        pytest.skip("torch.func requires PyTorch 2")
    x = torch.tensor([[0., 1.], [1., 2.]], dtype=torch.float64)
    gradient = torch.func.grad(lambda a: wasserstein_distance(a, a[:0]))(x)
    torch.testing.assert_close(gradient, x.new_tensor([[-0.5, 0.5]]).expand_as(x))


def _brute_force_squared(x, y):
    """Twice the squared 2-Wasserstein distance, over every matching, without rounding."""
    x, y = ([[Fraction(v) for v in point] for point in points] for points in (x, y))
    x_diagonal, y_diagonal = ([(d - b) ** 2 for b, d in points] for points in (x, y))
    best = None
    for columns in itertools.permutations(range(len(y) + len(x)), len(x)):
        cost = sum(c for j, c in enumerate(y_diagonal) if j not in columns)
        for (b, d), diagonal, j in zip(x, x_diagonal, columns):
            cost += 2 * ((b - y[j][0]) ** 2 + (d - y[j][1]) ** 2) if j < len(y) else diagonal
        best = cost if best is None else min(best, cost)
    return best


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("unit", [1.0, 2.0 ** -20, 2.0 ** -30, 2.0 ** -40, 2.0 ** 40])
@pytest.mark.parametrize("reverse", [False, True])
def test_distance_follows_the_unit(dtype, unit, reverse):
    x = (torch.tensor([[0., 2.]], dtype=dtype) * unit).requires_grad_()
    y = (torch.tensor([[0., 1.]], dtype=dtype) * unit).requires_grad_()
    distance = wasserstein_distance(y, x) if reverse else wasserstein_distance(x, y)
    torch.testing.assert_close(distance, x.new_tensor(unit), atol=0, rtol=1e-6)
    distance.backward()
    torch.testing.assert_close(x.grad, x.new_tensor([[0., 1.]]))
    torch.testing.assert_close(y.grad, y.new_tensor([[0., -1.]]))


@pytest.mark.parametrize("length", [2.0 ** -10, 2.0 ** -27, 2.0 ** -40])
@pytest.mark.parametrize("reverse", [False, True])
def test_short_intervals_far_apart(length, reverse):
    births = torch.arange(4, dtype=torch.float64)
    x = torch.stack((births, births + 2 * length), dim=1)
    y = torch.stack((births, births + length), dim=1).flip(0)
    distance = wasserstein_distance(y, x) if reverse else wasserstein_distance(x, y)
    # Each interval matches the one with the same birth, at distance `length`.
    torch.testing.assert_close(distance, x.new_tensor(2 * length), atol=0, rtol=1e-12)


@pytest.mark.parametrize("noise", [2.0 ** -10, 2.0 ** -27, 2.0 ** -40])
@pytest.mark.parametrize("reverse", [False, True])
def test_long_intervals_repeated_up_to_noise(noise, reverse):
    x = torch.tensor([[3., 2.], [1., 3.]], dtype=torch.float64) * noise
    y = torch.tensor([[2., 2.], [3., 0.]], dtype=torch.float64) * noise
    x, y = ((t + t.new_tensor([0., 1.])).requires_grad_() for t in (x, y))
    distance = wasserstein_distance(y, x) if reverse else wasserstein_distance(x, y)
    # Matching in reverse order costs 2 + 4. The given order costs 1 + 13.
    root = 6.0 ** 0.5
    torch.testing.assert_close(distance, x.new_tensor(root * noise), atol=0, rtol=1e-12)
    distance.backward()
    torch.testing.assert_close(x.grad, x.new_tensor([[0., 2.], [-1., 1.]]) / root)
    torch.testing.assert_close(y.grad, y.new_tensor([[1., -1.], [0., -2.]]) / root)


@pytest.mark.parametrize("length", [2.0 ** -10, 2.0 ** -27, 2.0 ** -40])
def test_long_interval_does_not_match_a_distant_short_one(length):
    x = torch.tensor([[0., 2 * length]], dtype=torch.float64)
    y = x.new_tensor([[5., 6.], [0., length]])
    expected = x.new_tensor(0.5 + length ** 2).sqrt()
    for a, b in ((x, y), (y, x)):
        torch.testing.assert_close(wasserstein_distance(a, b), expected, atol=0, rtol=1e-12)


def test_zero_lifetimes_stay_on_the_diagonal():
    x = torch.tensor([[1., 1.], [3., 3.]], requires_grad=True)
    y = torch.tensor([[5., 5.], [7., 7.], [9., 9.]])
    distance = wasserstein_distance(x, y)
    distance.backward()
    assert distance.item() == 0
    torch.testing.assert_close(x.grad, torch.zeros_like(x))
    # A zero lifetime costs nothing beside other intervals either.
    x = torch.tensor([[1., 1.], [0., 2.]], dtype=torch.float64) * 2.0 ** -30
    torch.testing.assert_close(wasserstein_distance(x, x[1:]), x.new_zeros(()))


@pytest.mark.parametrize("small", [1e-3, 1e-6, 1e-8, 1e-10, 1e-13])
@pytest.mark.parametrize("long", [False, True])
def test_distance_matches_every_enumerated_matching(small, long):
    rng = np.random.default_rng(int(-np.log10(small)))
    for _ in range(12):
        # Points in two groups. Their offsets are small, and so are the lifetimes unless `long`.
        centers = np.repeat(rng.random((2, 1)), 2, axis=1)
        centers[:, 1] += 0.5 + rng.random(2) if long else 0.0
        groups = rng.integers(0, 2, 4)
        x = centers[groups] + small * rng.random((4, 2))
        # An unmatched long interval would hide the small distances.
        y = centers[rng.permutation(groups)][:4 if long else 3]
        y += small * rng.random(y.shape)
        expected = Fraction(_brute_force_squared(x.tolist(), y.tolist()), 2)
        for a, b in ((x, y), (y, x)):
            value = wasserstein_distance(a, b).item()
            assert abs(Fraction(value) ** 2 / expected - 1) < 1e-10


def test_repeated_points_use_the_exact_solver_only_when_needed(monkeypatch):
    from cripser import _distance_assignment as assignment

    solved = []
    solve = assignment._component_matching
    monkeypatch.setattr(assignment, "_component_matching",
                        lambda costs: solved.append(len(costs)) or solve(costs))
    x = np.random.default_rng(0).random((64, 2)).cumsum(axis=1)
    for noise in (0.0, 1e-9, 1e-3, 1e-1):
        wasserstein_distance(x, x[::-1] + noise)
    assert not solved
    # Nearly equal long intervals need it.
    group = np.array([0.0, 1.0]) + 1e-9 * x
    wasserstein_distance(group, group[::-1] + 1e-9 * x)
    assert solved
