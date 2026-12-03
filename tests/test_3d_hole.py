import numpy as np

from cripser import datasets


def test_3d_sphere_ph(compute_ph_raw):
    arr = np.where(datasets.sphere((5,) * 3) <= 0.85, 0.0, 1.0)
    ph = compute_ph_raw(arr, maxdim=2)
    assert ph.ndim == 2 and ph.shape[1] == 9
    np.testing.assert_array_equal(ph[ph[:, 0] == 2, 1:3], [[0.0, 1.0]])
    assert 0 in ph[:, 0]


def test_tcripser_shims_use_the_t_construction():
    import cripser
    import cripser.tcripser
    import tcripser

    assert tcripser.computePH is cripser.tcripser.computePH is cripser.computePH_T
