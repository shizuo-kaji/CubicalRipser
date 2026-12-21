import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cripser import compute_ph_torch, finite_lifetimes


def test_compute_ph_torch_backward_matches_locations_1d():
    arr = torch.tensor([0.0, 2.0, 1.0, 3.0], dtype=torch.float64, requires_grad=True)
    ph = compute_ph_torch(arr, maxdim=0, filtration="V")

    loss = finite_lifetimes(ph, dim=0).sum()
    loss.backward()

    assert arr.grad is not None
    expected = torch.zeros_like(arr)

    ph_np = ph.detach().cpu().numpy()
    finite_mask = (
        (ph_np[:, 0].astype(np.int64) == 0)
        & np.isfinite(ph_np[:, 2])
    )
    for row in ph_np[finite_mask]:
        birth_x = int(round(row[3]))
        death_x = int(round(row[6]))
        expected[birth_x] -= 1.0
        expected[death_x] += 1.0

    assert torch.allclose(arr.grad, expected)


def test_compute_ph_torch_backward_returns_one_gradient_per_input():
    # Also when the image needs no gradient, but another argument does.
    import inspect
    from types import SimpleNamespace

    from cripser.torch_utils import _ComputePHTorch

    n_inputs = len(inspect.signature(_ComputePHTorch.forward).parameters) - 1
    ctx = SimpleNamespace(needs_input_grad=(False,) * n_inputs)
    assert len(_ComputePHTorch.backward(ctx, torch.zeros((0, 9)))) == n_inputs


def test_compute_ph_torch_preserves_input_grad_dtype():
    arr = torch.tensor([[0.0, 1.0], [3.0, 2.0]], dtype=torch.float32, requires_grad=True)
    ph = compute_ph_torch(arr, maxdim=0, filtration="V")
    loss = ph[:, 1].sum()
    loss.backward()

    assert arr.grad is not None
    assert arr.grad.dtype == arr.dtype


def test_vietoris_rips_complex_torch_backward_finite_lifetimes():
    pytest.importorskip("gudhi")
    from cripser.rips_utils import VietorisRipsComplex

    points = torch.tensor(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )

    vr = VietorisRipsComplex(max_dimension=1, max_edge_length=2.0)
    ph = vr(points)

    assert ph.ndim == 2
    assert ph.shape[1] == 9
    assert ph.dtype == points.dtype

    loss = finite_lifetimes(ph, dim=0).sum() + finite_lifetimes(ph, dim=1).sum()
    loss.backward()

    assert points.grad is not None
    assert points.grad.dtype == points.dtype
    assert torch.isfinite(points.grad).all()
    assert torch.linalg.vector_norm(points.grad).item() > 0.0


@pytest.mark.parametrize("filtration", ["V", "T"])
@pytest.mark.parametrize("top_dim", [False, True])
@pytest.mark.parametrize("periodic", [False, True])
def test_embedded_endpoint_gradients(filtration, top_dim, periodic):
    # Distinct input values keep pairings fixed under finite differences.
    # Compare individual endpoints so a sign error cannot cancel in a sum.
    x = torch.rand((3, 4), dtype=torch.double, requires_grad=True,
                   generator=torch.Generator().manual_seed(125))

    def endpoints(image):
        ph = compute_ph_torch(image, filtration=filtration, embedded=True,
                              top_dim=top_dim, periodic=periodic)
        values = ph[:, 1:3]
        return values[values.abs() < 2]  # exclude boundary -DBL_MAX and infinity

    assert endpoints(x).numel() > 0
    assert torch.autograd.gradcheck(endpoints, (x,))


def test_invalid_endpoint_with_nan_gradient_does_not_reach_first_voxel():
    x = torch.tensor([0., 2., 1.], dtype=torch.double, requires_grad=True)
    ph = compute_ph_torch(x, maxdim=0)
    upstream = torch.zeros_like(ph)
    upstream[:, 1] = 1
    upstream[torch.isinf(ph[:, 2]), 2] = float("nan")
    ph.backward(upstream)
    torch.testing.assert_close(x.grad, x.new_tensor([1., 0., 1.]))
