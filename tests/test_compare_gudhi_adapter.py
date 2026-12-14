import subprocess
from pathlib import Path

import numpy as np
import pytest


# The adapter has no branch that depends on the construction and the layout together.
@pytest.mark.parametrize(("construction", "shape", "order"), [("V", (7, 8), "C"), ("T", (7, 8, 9), "F")])
def test_gudhi_subprocess_preserves_diagonal_connectivity_and_cavities(
    tmp_path, monkeypatch, shape, order, construction
):
    pytest.importorskip("gudhi")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from demo.compare.gudhi_adapter import prepare_gudhi

    # A shell encloses its center at level 1. A separate minimum touches
    # the shell diagonally, so it is a second component only under V.
    image = np.full(shape, 3, dtype=np.uint8, order=order)
    image[(slice(1, 4),) * image.ndim] = 1
    image[(2,) * image.ndim] = 2
    image[(4,) * image.ndim] = 1
    command, read_pairs = prepare_gudhi(tmp_path, tmp_path, image, construction=construction)
    subprocess.run(command, cwd=tmp_path, check=True)
    expected = [(0, 1, np.inf), (image.ndim - 1, 1, 2)]
    if construction == "V":
        expected.append((0, 1, 3))
    assert sorted(map(tuple, read_pairs())) == sorted(expected)
