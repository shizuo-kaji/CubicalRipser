# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
from concurrent.futures import ThreadPoolExecutor

import pytest

torch = pytest.importorskip("torch")

from cripser.torch import compute_ph, compute_ph_batch
from cripser.torch_utils import _check_mps_shape
from helpers import mps_works


def test_mps_coordinate_limit_without_allocation():
    # The last zero-based index, not the axis length, must fit in float32.
    _check_mps_shape((2, 2**24 + 1))
    with pytest.raises(ValueError, match="coordinates"):
        _check_mps_shape((2, 2**24 + 2))


# The losses run on MPS in test_losses.py.
@pytest.mark.skipif(not mps_works(), reason="MPS unavailable")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_mps_matches_the_cpu(dtype):
    # A ring and a constant image. All values are exactly representable in fp16.
    image = torch.full((2, 3, 3), 0.5, dtype=dtype)
    image[0].fill_(0.75)
    image[0, 1, 1] = 0.125
    with ThreadPoolExecutor(max_workers=2) as pool:
        for compute in (
            lambda x, _: [compute_ph(x[0], filtration="T", embedded=True)],
            lambda x, _: compute_ph_batch(-x), lambda x, executor: compute_ph_batch(-x, executor=executor),
        ):
            cpu, mps = image.clone().requires_grad_(), image.to("mps").requires_grad_()
            expected, actual = compute(cpu, None), compute(mps, pool)
            assert len(expected) == len(actual)
            for reference, result in zip(expected, actual):
                assert result.device == mps.device and result.dtype == torch.float32
                assert torch.equal(result.detach().cpu(), reference.detach().float())
            # Supply finite gradients directly, even for infinite endpoints.
            for tables in (expected, actual):
                torch.autograd.backward(tables, [torch.ones_like(t) for t in tables])
            assert cpu.grad.count_nonzero() > 0
            assert mps.grad.device == mps.device and mps.grad.dtype == mps.dtype
            assert torch.equal(mps.grad.cpu(), cpu.grad)
