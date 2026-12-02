"""Running the CLI programs in tests.

The programs are taken from $CRIPSER_CLI_DIR (default build/, as in the
development instructions); tests marked `requires_cli` are skipped without
them.
"""

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

CLI_DIR = Path(os.environ.get("CRIPSER_CLI_DIR", Path(__file__).parent.parent / "build"))
PROGRAMS = {"V": CLI_DIR / "cubicalripser", "T": CLI_DIR / "tcubicalripser"}

requires_cli = pytest.mark.skipif(
    not all(p.exists() for p in PROGRAMS.values()),
    reason=f"CLI programs not found in {CLI_DIR}",
)


def run_cli_process(tmp_path, arr, filtration, *options):
    """The completed process of the program of `filtration` on `arr`."""
    src = tmp_path / "input.npy"
    np.save(src, arr)
    return subprocess.run(
        [str(PROGRAMS[filtration]), *options, "--output", str(tmp_path / "output.csv"), str(src)],
        capture_output=True,
        text=True,
    )


def run_cli(tmp_path, arr, filtration, *options):
    """The table the program of `filtration` writes for `arr`."""
    run_cli_process(tmp_path, arr, filtration, *options).check_returncode()
    out = tmp_path / "output.csv"
    if out.stat().st_size == 0:
        return np.zeros((0, 9))
    return np.loadtxt(out, delimiter=",", ndmin=2)
