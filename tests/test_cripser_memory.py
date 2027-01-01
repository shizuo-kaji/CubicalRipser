# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""Repeated calls must not leak memory."""

import gc
import os
import platform

import numpy as np
import pytest

import cripser


@pytest.mark.skipif(platform.system() != "Linux", reason="reads the memory in use from /proc")
def test_memory_does_not_grow():
    arr = np.random.default_rng(0).random((50, 50, 50))

    def memory_after(calls):
        for _ in range(calls):
            cripser.computePH(arr, maxdim=2)
        gc.collect()
        with open("/proc/self/statm", encoding="utf-8") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")

    memory_after(8)
    before = memory_after(5)
    assert memory_after(10) - before <= 4 * 2**20
