# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
import subprocess
import sys


def test_numpy_api_loads_without_optional_libraries():
    # Use a fresh interpreter because collection can already have imported torch.
    subprocess.run([sys.executable, "-c", """
import sys
import numpy as np
import cripser

ph = cripser.compute_ph(np.array([1., 0., 1.]))
cripser.persistence_image(ph, birth_range=(0, 1), life_range=(0, 1))
assert cripser.finite_lifetimes(ph).tolist() == [] and len(cripser.select_pairs(ph, top=1)) == 1
assert not {"torch", "ot", "matplotlib"}.intersection(sys.modules)
assert set(cripser.__all__) <= set(dir(cripser))

# The public functions are still importable when their dependencies are absent.
sys.modules.update(torch=None, ot=None)
from cripser import *
for function, library in [(compute_ph_torch, "PyTorch"), (wasserstein_distance, "POT")]:
    try:
        function()
    except ImportError as exc:
        assert library in str(exc)
    else:
        raise AssertionError(function)
"""], check=True)


def test_tcripser_shims_use_the_t_construction():
    import cripser
    import cripser.tcripser
    import tcripser

    assert tcripser.computePH is cripser.tcripser.computePH is cripser.computePH_T
