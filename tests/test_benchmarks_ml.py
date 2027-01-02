# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
from concurrent.futures import ThreadPoolExecutor

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("gudhi")
from demo.benchmarks import run_ml_benchmarks as bench


def test_segmentation_splits_have_distinct_targets_with_the_expected_topology():
    for dims, generate, seed in ((2, bench.make_2d_hard, 5000), (3, bench.make_3d_hard, 7000)):
        _, train = generate(6, seed)
        _, test = generate(6, seed + 1000)
        bench._check_split(train, test, dims)
        with pytest.raises(ValueError, match="Repeated"):
            bench._check_split(train, train, dims)


def test_cached_betti_targets_preserve_losses_and_gradients():
    rng = torch.Generator().manual_seed(17)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for sdims in (2, 3):
            probs = torch.rand((2, 1) + (5,) * sdims, dtype=torch.float64,
                               generator=rng, requires_grad=True)
            masks = torch.zeros_like(probs)
            masks[0] = 1
            masks[0, 0][(2,) * sdims] = 0
            counts = bench.cached_mask_betti(masks, sdims)
            reference = bench.GudhiTopologicalLoss(spatial_dims=sdims)
            loss = reference(probs, masks)
            grad, = torch.autograd.grad(loss, probs)
            for fn in (reference, bench.TopologicalLoss(spatial_dims=sdims)):
                for kwargs in ({"target_betti": counts}, {}):
                    target = None if kwargs else masks
                    actual = fn(probs, target, executor=pool, **kwargs)
                    torch.testing.assert_close(actual, loss)
                    torch.testing.assert_close(torch.autograd.grad(actual, probs)[0], grad)
