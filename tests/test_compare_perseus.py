import os
from pathlib import Path

import numpy as np


def test_perseus_reads_triplets_and_restores_infinite_deaths(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from demo.compare.perseus import prepare_perseus

    directory = tmp_path / "perseus"
    directory.mkdir()
    (directory / ("perseus.exe" if os.name == "nt" else "perseus")).touch()
    image = np.asfortranarray([[0, 5, 0], [5, 0, 5]], dtype=np.uint8)
    command, read_pairs = prepare_perseus(tmp_path, tmp_path, image)
    assert command[command.index("--coeff") + 1] == "2"
    np.testing.assert_array_equal(np.load(tmp_path / "image.npy"), image)
    (tmp_path / "stdout.txt").write_text("0 0 -1\n1 0 5\n1 0 5\n")
    np.testing.assert_array_equal(read_pairs(), [[0, 0, np.inf], [1, 0, 5], [1, 0, 5]])
