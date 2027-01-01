# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
import numpy as np
import pytest

pytest.importorskip("gudhi", reason="GUDHI is required for Rips utilities.")

from cripser import finite_lifetimes, persistence_image
from cripser.rips_utils import VietorisRipsComplex, compute_ph

SQUARE = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])


def test_table_of_a_square():
    ph = compute_ph(SQUARE, maxdim=1, max_edge_length=2.0, location="yes")
    assert ph.shape == (5, 9)
    np.testing.assert_allclose(ph[np.lexsort(ph[:, 2::-1].T), :3], [
        [0, 0, 1], [0, 0, 1], [0, 0, 1], [0, 0, np.inf], [1, 1, np.sqrt(2)]])
    # The values are the lengths of the edges at the creator and the destroyer.
    ends = ph[:, 3:].astype(int)
    finite = np.isfinite(ph[:, 2])
    for value, edges in ((ph[finite, 2], ends[finite, 3:5]), (ph[ph[:, 0] == 1, 1], ends[ph[:, 0] == 1, :2])):
        np.testing.assert_allclose(value, np.linalg.norm(SQUARE[edges[:, 0]] - SQUARE[edges[:, 1]], axis=1))
    short = compute_ph(SQUARE, maxdim=1, max_edge_length=2.0, location="no")
    np.testing.assert_array_equal(short, ph[:, :3])
    assert persistence_image(ph, homology_dims=(0, 1), n_birth_bins=8, n_life_bins=8).all(axis=(1, 2)).any()


def test_tensors_have_a_gradient():
    torch = pytest.importorskip("torch")
    vr = VietorisRipsComplex(max_dimension=1, max_edge_length=2.0)
    x = torch.tensor(SQUARE, requires_grad=True)
    ph = vr(x)
    np.testing.assert_array_equal(ph.detach(), compute_ph(SQUARE, maxdim=1, max_edge_length=2.0))
    assert len(vr.diagram) == len(vr.pairing) == 2
    assert all(set(block) == {"finite", "essential"} for block in vr.pairing)
    # Distinct distances keep the pairs fixed under finite differences.
    y = (x.detach() + torch.tensor([[0.1, 0.0], [0.1, 0.0], [0.0, 0.2], [0.0, 0.13]])).requires_grad_()
    assert torch.autograd.gradcheck(lambda points: finite_lifetimes(compute_ph(points, maxdim=1)), (y,))

    pytest.importorskip("ot")
    from cripser import wasserstein_distance

    wasserstein_distance(ph, compute_ph(y, maxdim=1, max_edge_length=2.0), dim=0).backward()
    assert x.grad.any() and y.grad.any()
