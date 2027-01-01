# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
import os
import shutil
import subprocess
import sys
import tempfile
from importlib.machinery import EXTENSION_SUFFIXES
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parent.parent

# Test this checkout, here and in subprocesses, even if another cripser is
# installed and however pytest was started.
sys.path.insert(0, str(ROOT))
os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")]))

# Loaded by path: the package cannot be imported while its extension is missing
# or was built from other sources.
_spec = spec_from_file_location("_cripser_build_check", ROOT / "cripser" / "_build_check.py")
_build_check = module_from_spec(_spec)
_spec.loader.exec_module(_build_check)


def pytest_sessionstart(session):
    # Test modules import cripser during collection, before fixtures run.
    package = ROOT / "cripser"
    for suffix in EXTENSION_SUFFIXES:
        stale = package / ("tcripser" + suffix)
        if stale.is_file():
            pytest.exit(f"Delete {stale}, left by an older build.", returncode=1)
    # The first of these is the one that Python imports.
    extensions = [package / ("_cripser" + suffix) for suffix in EXTENSION_SUFFIXES]
    extension = next((path for path in extensions if path.is_file()), None)
    if extension is None or not _build_check.is_current(extension):
        # In a temporary directory, so that no build output stays in the checkout.
        tmp = tempfile.mkdtemp()
        try:
            build = subprocess.run([sys.executable, "setup.py", "build_ext", "--inplace",
                                    "--build-temp", tmp, "--build-lib", tmp], cwd=ROOT)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        if build.returncode != 0:
            pytest.exit("The extension in cripser/ is missing or was not built from the current src/, "
                        "and building it failed (see above).", returncode=1)
        if extension is not None and not _build_check.is_current(extension):
            # The build has another suffix, which Python tries later.
            pytest.exit(f"Delete {extension}, left by an older build.", returncode=1)


@pytest.fixture(params=["V", "T"])
def compute_ph_raw(request):
    import cripser

    return cripser.computePH if request.param == "V" else cripser.computePH_T


@pytest.fixture(scope="session")
def check_current():
    """Fail on a program or library that was not built from the current sources."""

    def check(binary):
        if not _build_check.is_current(binary):
            pytest.fail(f"{binary} was not built from the current src/; build it again")

    return check


@pytest.fixture
def run_cli_process(tmp_path, check_current):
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
        check_current(program)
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
