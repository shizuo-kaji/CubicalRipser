# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
import itertools

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cripser import compute_ph, compute_ph_torch


def test_compute_ph_torch_takes_the_options_of_compute_ph():
    image = np.random.default_rng(6).random((6, 5, 4, 3)).round(2)
    for options in ({}, dict(filtration="T"), dict(maxdim=1), dict(periodic=(True, False, True, False)),
                    dict(coeff=3), dict(threshold=0.4), dict(embedded=True), dict(top_dim=True, filtration="T"),
                    dict(location="none"), dict(critical=False), dict(n_threads=1)):
        for dtype in (torch.float64, torch.float32):
            x = torch.tensor(image, dtype=dtype, requires_grad=True)
            ph = compute_ph_torch(x, **options)
            np.testing.assert_array_equal(ph.detach().numpy(), compute_ph(x.detach().numpy(), **options))
            ph[torch.isfinite(ph[:, 1]), 1].sum().backward()
            assert x.grad.dtype == dtype and x.grad.any()
    with pytest.raises(TypeError):
        compute_ph_torch(x, coeff=3.7)


def test_compute_ph_torch_backward_returns_one_gradient_per_input():
    # Also when the image needs no gradient, but another argument does.
    import inspect
    from types import SimpleNamespace

    from cripser.torch_utils import _ComputePHTorch

    n_inputs = len(inspect.signature(_ComputePHTorch.forward).parameters) - 1
    ctx = SimpleNamespace(needs_input_grad=(False,) * n_inputs)
    assert len(_ComputePHTorch.backward(ctx, torch.zeros((0, 9)))) == n_inputs


def test_the_threshold_is_a_constant():
    x = torch.tensor([0.0, 2.0, 1.0, 5.0, 3.0], dtype=torch.float64, requires_grad=True)
    ph = compute_ph_torch(x, threshold=4.0)  # [0, 4), [1, 2) and [3, 4)
    assert (ph[:, 2] == 4.0).sum() == 2
    ph[:, 2].sum().backward()
    np.testing.assert_array_equal(x.grad.numpy(), [0, 1, 0, 0, 0])


@pytest.mark.parametrize("filtration", ["V", "T"])
def test_endpoint_gradients(filtration):
    # Distinct input values keep pairings fixed under finite differences.
    # Compare individual endpoints so a sign error cannot cancel in a sum.
    x = torch.rand((3, 4), dtype=torch.double, requires_grad=True,
                   generator=torch.Generator().manual_seed(125))
    for embedded, top_dim, periodic in itertools.product([False, True], repeat=3):
        def endpoints(image):
            ph = compute_ph_torch(image, filtration=filtration, embedded=embedded,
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
