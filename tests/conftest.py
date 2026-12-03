import os
import subprocess
import sys
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parent.parent


def pytest_sessionstart(session):
    # Test modules import cripser during collection, before fixtures run.
    package = ROOT / "cripser"
    for suffix in EXTENSION_SUFFIXES:
        stale = package / ("tcripser" + suffix)
        if stale.is_file():
            pytest.exit(f"Delete {stale}, left by an older build.", returncode=1)
    if not any((package / ("_cripser" + suffix)).is_file() for suffix in EXTENSION_SUFFIXES):
        subprocess.run([sys.executable, "setup.py", "build_ext", "--inplace"], cwd=ROOT, check=True)


@pytest.fixture(params=["V", "T"])
def compute_ph_raw(request):
    import cripser

    return cripser.computePH if request.param == "V" else cripser.computePH_T


@pytest.fixture
def run_cli_process(tmp_path):
    directory = Path(os.environ.get("CRIPSER_CLI_DIR", ROOT / "build"))
    suffix = ".exe" if os.name == "nt" else ""

    def run(arr, filtration, *options, output_name="output.csv"):
        name = {"V": "cubicalripser", "T": "tcubicalripser"}[filtration] + suffix
        program = directory / name
        if not program.is_file():
            program = directory / "Release" / name  # multi-config CMake build
        if not program.is_file():
            message = f"{name} not found in {directory}"
            if "CRIPSER_CLI_DIR" in os.environ:
                pytest.fail(message)
            pytest.skip(message)
        if isinstance(arr, Path):
            src = arr
        else:
            src = tmp_path / "input.npy"
            np.save(src, arr)
        return subprocess.run(
            [str(program), *options, "--output", str(tmp_path / output_name), str(src)],
            capture_output=True, text=True,
        )

    return run


@pytest.fixture
def run_cli(tmp_path, run_cli_process):
    def run(arr, filtration, *options):
        run_cli_process(arr, filtration, *options).check_returncode()
        out = tmp_path / "output.csv"
        if out.stat().st_size == 0:
            return np.empty((0, 11 if arr.ndim == 4 else 9))
        return np.loadtxt(out, delimiter=",", ndmin=2)

    return run
