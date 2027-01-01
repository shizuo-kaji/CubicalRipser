# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""An extension left from other sources must not compute silently."""

from pathlib import Path
from types import SimpleNamespace
import shutil
import subprocess
import sys

import pytest

import cripser
from cripser import _build_check, _cripser

ROOT = Path(__file__).resolve().parent.parent


def test_tests_import_this_checkout():
    assert Path(cripser.__file__).parent == ROOT / "cripser"
    out = subprocess.run([sys.executable, "-c", "import cripser; print(cripser.__file__)"],
                         capture_output=True, text=True, check=True, cwd=Path(sys.executable).parent)
    assert Path(out.stdout.strip()).parent == ROOT / "cripser"


def test_extension_holds_the_digest_of_the_sources():
    assert _cripser._source_digest == _build_check.source_digest(ROOT)
    assert _build_check.is_current(Path(_cripser.__file__))


@pytest.mark.parametrize("digest", ["0" * 64, None])
def test_extension_from_other_sources_is_refused(digest):
    # None: built before the digest was recorded.
    stale = SimpleNamespace(__file__="_cripser.so")
    if digest is not None:
        stale._source_digest = digest
    with pytest.raises(ImportError, match="not built from the current sources"):
        _build_check.require_current(stale)


def test_installed_package_is_not_checked(monkeypatch, tmp_path):
    monkeypatch.setattr(_build_check.source_digest, "__defaults__", (tmp_path,))
    _build_check.require_current(SimpleNamespace(__file__="_cripser.so"))


def test_cmake_and_python_digests_agree(tmp_path):
    cmake = shutil.which("cmake")
    if cmake is None:
        pytest.skip("needs cmake")
    (tmp_path / "src").mkdir()
    for name in ("b.cpp", "B.h", "a_1.hpp", "a.cpp", "cubicalripser_pybind.cpp", "notes.txt"):
        (tmp_path / "src" / name).write_bytes(name.encode() + b"\r\n")
    (tmp_path / "CMakeLists.txt").write_text("project(x)\n")
    (tmp_path / "include").mkdir()
    (tmp_path / "include" / "cripser.h").write_text("int f(void);\n")
    header = tmp_path / "digest.h"
    subprocess.run([cmake, f"-DSOURCE_DIR={tmp_path.as_posix()}", f"-DOUTPUT={header.as_posix()}",
                    "-P", str(ROOT / "cmake" / "source_digest.cmake")], check=True)
    assert f'"{_build_check.source_digest(tmp_path)}"' in header.read_text()
