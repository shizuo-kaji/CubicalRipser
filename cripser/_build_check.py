# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""Refuse a compiled extension that was not built from the sources beside it.

In a source checkout the extension stays in this directory when ``src/``
changes, by an edit, a ``git pull`` or a synced folder, and would go on
computing with the old code. Every binary built by CMake holds a digest of its
sources (``cmake/source_digest.cmake``), which is compared here with that of
the current ones. An installed package has no ``src/`` beside it.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def source_digest(root: Path = ROOT) -> str | None:
    """Digest of the C++ sources of the checkout at ``root``; ``None`` if it is not one."""
    if not (root / "src" / "cubicalripser_pybind.cpp").is_file():
        return None
    names = [f"src/{p.name}" for p in (root / "src").iterdir() if p.suffix in (".cpp", ".h", ".hpp")]
    lines = "".join(
        f"{name} {hashlib.sha256((root / name).read_bytes()).hexdigest()}\n"
        for name in sorted([*names, "CMakeLists.txt", "include/cripser.h"])
    )
    return hashlib.sha256(lines.encode()).hexdigest()


def is_current(binary: Path) -> bool:
    """Whether a compiled program or library was built from this checkout's sources."""
    return source_digest().encode() in binary.read_bytes()


def require_current(extension) -> None:
    """Raise ``ImportError`` for an extension not built from this checkout's sources."""
    digest = source_digest()
    if digest is not None and getattr(extension, "_source_digest", None) != digest:
        raise ImportError(
            f"{extension.__file__} was not built from the current sources in {ROOT / 'src'}. "
            f"Rebuild it with `pip install -e . --no-build-isolation` in {ROOT}."
        )
