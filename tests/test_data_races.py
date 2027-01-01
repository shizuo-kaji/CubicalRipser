# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""The programs on several threads, with the output of one.

The CI also runs this file with programs built by ``-fsanitize=thread``
(.github/workflows/tests.yml), which exit with an error at a data race.
"""

import numpy as np
import pytest


def _run(run_cli_process, tmp_path, arr, filtration, options):
    out = run_cli_process(arr, filtration, *options, output_name="out.npy")
    assert out.returncode == 0, out.stderr[-4000:]
    return np.load(tmp_path / "out.npy")


# Large enough for the copy into the grid and the top dimension to use several
# workers too (worker_count in dense_cubical_grids.h and persistence.cpp), and
# the largest images for the 2D sweeps in tiles (tiled_sweeps_pay in ph_2d.cpp).
@pytest.mark.parametrize("shape, options", [
    ((600001,), []),
    ((600001,), ["--embedded"]),
    ((520, 510), []),
    ((520, 510), ["--maxdim", "0"]),
    ((520, 510), ["--embedded"]),
    ((520, 510), ["--top_dim"]),
    ((520, 510), ["--top_dim", "--embedded"]),
    ((520, 510), ["--periodic"]),
    ((1450, 1440), []),
    ((900, 890), ["--maxdim", "0"]),
    ((1450, 1440), ["--top_dim"]),
    ((1450, 1440), ["--top_dim", "--periodic"]),
    ((1450, 1440), ["--periodic"]),
    ((64, 63, 66), []),
    ((64, 63, 66), ["--no-critical", "--maxdim", "0"]),
    ((64, 63, 66), ["--coeff", "3"]),
    ((64, 63, 66), ["--embedded"]),
    ((64, 63, 66), ["--periodic"]),
    ((64, 63, 66), ["--top_dim"]),
    ((64, 63, 66), ["--top_dim", "--periodic"]),
    ((18, 19, 17, 18), []),
    ((18, 19, 17, 18), ["--periodic", "--coeff", "3"]),
], ids=lambda v: " ".join(v) if isinstance(v, list) else f"{len(v)}D")
def test_threads(run_cli_process, tmp_path, shape, options):
    rng = np.random.default_rng(3)
    for arr in (rng.random(shape), np.asfortranarray(rng.integers(40, size=shape) / 4)):
        for filtration in "VT":
            expected, got = (
                _run(run_cli_process, tmp_path, arr, filtration, [*options, "--threads", threads])
                for threads in ("1", "4"))
            assert len(expected)
            np.testing.assert_array_equal(got, expected)
