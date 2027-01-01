# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import cripser
from demo import cr


def test_demo_reads_volume_in_array_axis_order(tmp_path):
    volume = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
    for name in ("volume.txt", "volume.complex"):
        cripser.save_image(volume, tmp_path / name)
        loaded, _ = cr.load_vol([str(tmp_path / name)])
        np.testing.assert_array_equal(loaded, volume)


@pytest.mark.parametrize("backend", ["cubicalripser", "gudhi"])
def test_demo_csv_matches_backend_and_preserves_endpoints(tmp_path, backend):
    if backend == "gudhi":
        pytest.importorskip("gudhi")
    # A ring with a hole and an extra minimum gives both H0 and H1 intervals.
    field = np.array([[0, 2, 1], [0, 5, 3], [0, 0, 0]], dtype=np.float64) * 1e-12
    path, output = tmp_path / "field.npy", tmp_path / "pairs.csv"
    np.save(path, field)
    subprocess.run([sys.executable, str(Path(cr.__file__)), str(path), "--software", backend,
                    "--maxdim", "0", "-o", str(output)], check=True)
    columns = output.read_text().splitlines()[0].removeprefix("# ").split(",")
    table = np.loadtxt(output, delimiter=",", ndmin=2)
    expected = cripser.computePH(field, maxdim=0)
    if backend == "gudhi":
        assert columns == ["dim", "birth", "death"]
        expected = expected[:, :3].copy()
        expected[expected[:, 2] == np.finfo(float).max, 2] = np.inf
        # The backends order intervals differently.
        table = table[table[:, 1].argsort()]
        expected = expected[expected[:, 1].argsort()]
    else:
        assert columns == ["dim", "birth", "death", "birth_x", "birth_y", "birth_z",
                           "death_x", "death_y", "death_z"]
    assert np.any(np.isclose(expected[:, 1], 1e-12, atol=0))
    np.testing.assert_array_equal(table, expected)


def test_demo_numpy_batch_preserves_input_on_rerun(tmp_path):
    path = tmp_path / "field.npy"
    field = np.array([[0., 3., 5.], [4., 1., 6.]])
    np.save(path, field)
    # A diagram left by an earlier run is neither read as input nor kept stale.
    np.save(tmp_path / "field.ph.npy", np.zeros((1, 9)))
    command = [sys.executable, str(Path(cr.__file__)), str(tmp_path), "--batch", "1", "-it", "npy",
               "--filtration", "T", "--shift_value", "7"]
    subprocess.run(command, check=True)
    np.testing.assert_array_equal(np.load(path), field)
    np.testing.assert_array_equal(np.load(tmp_path / "field.ph.npy"), cripser.computePH_T(field + 7))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["field.npy", "field.ph.npy"]


@pytest.mark.parametrize("options", [[], ["--sort"], ["-it", "npy"]])
def test_demo_stacks_a_directory_in_numeric_order(tmp_path, options):
    slices = np.random.default_rng(0).random((4, 5, 6))
    scan = tmp_path / "scan [1]"  # not a pattern for the files
    scan.mkdir()
    for values, name in zip(slices, ["s1_1", "s1_2", "s1_10", "s2_1"]):
        np.save(scan / f"{name}.npy", values)
    output = tmp_path / "out.npy"
    subprocess.run([sys.executable, str(Path(cr.__file__)), str(scan), *options,
                    "-o", str(output)], check=True)
    np.testing.assert_array_equal(np.load(output), cripser.computePH(slices))
