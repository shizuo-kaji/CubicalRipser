# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""Build script that drives CMake to compile the nanobind extension.

The package description resolves README links for display on PyPI.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path
from typing import List
from urllib.parse import urljoin

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


def pypi_readme() -> str:
    readme = Path(__file__).with_name("README.md").read_text(encoding="utf-8")
    base = "https://github.com/shizuo-kaji/CubicalRipser/blob/main/README.md"
    # Resolve both Markdown images and the responsive <picture> sources.
    raw = "https://raw.githubusercontent.com/shizuo-kaji/CubicalRipser/main/README.md"
    readme = re.sub(
        r'((?<=!\[)[^\]]*\]\(|\bsrc(?:set)?=")([^\s)"]+)(?=[)"])',
        lambda match: match.group(1) + urljoin(raw, match.group(2)),
        readme,
    )
    return re.sub(
        r"(?<=\]\()([^\s)]+)(?=\))",
        lambda match: urljoin(base, match.group(1)),
        readme,
    )


class CMakeExtension(Extension):
    """A setuptools Extension that is built by CMake.

    Parameters
    - name: Python import path for the built extension (e.g. "cripser._cripser").
    - target: CMake target name to build (e.g. "_cripser").
    - sourcedir: CMake source directory (default: project root).
    - py_limited_api: forwarded to setuptools so the extension filename uses the
      ``.abi3.<ext>`` suffix (matches what nanobind emits when STABLE_ABI is
      active on Python ≥3.12).
    """

    def __init__(
        self,
        name: str,
        *,
        target: str,
        sourcedir: str = "",
        py_limited_api: bool = False,
    ) -> None:
        super().__init__(name, sources=[], py_limited_api=py_limited_api)
        self.target = target
        self.sourcedir = os.path.abspath(sourcedir)


class CMakeBuild(build_ext):
    """Invoke CMake to configure and build the requested target, then copy it
    to the correct `build_lib` location for packaging.
    """

    def build_extension(self, ext: CMakeExtension) -> None:  # type: ignore[override]
        assert isinstance(ext, CMakeExtension)

        # Compute build and output dirs
        ext_fullpath = Path(self.get_ext_fullpath(ext.name)).resolve()
        extdir = ext_fullpath.parent
        build_temp = Path(self.build_temp).resolve()
        build_temp.mkdir(parents=True, exist_ok=True)

        cfg = "Debug" if self.debug else "Release"
        if not getattr(self, "_configured", False):
            version = os.environ.get("CRIPSER_VERSION") or self.distribution.get_version()
            configure_cmd: List[str] = [
                "cmake",
                f"-DCMAKE_BUILD_TYPE={cfg}",
                "-DPython_EXECUTABLE=" + sys.executable,
                f"-DCRIPSER_VERSION={version}",
            ]
            if sys.platform == "darwin":
                deployment_target = os.environ.get("MACOSX_DEPLOYMENT_TARGET") or sysconfig.get_config_var(
                    "MACOSX_DEPLOYMENT_TARGET"
                )
                if deployment_target:
                    configure_cmd.append(f"-DCMAKE_OSX_DEPLOYMENT_TARGET={deployment_target}")

                # A universal2 Python advertises both slices even without ARCHFLAGS.
                # cibuildwheel can override the interpreter defaults for each target.
                arch_flags = os.environ.get("ARCHFLAGS") or sysconfig.get_config_var("CFLAGS") or ""
                arch_tokens = shlex.split(arch_flags)
                archs = [
                    arch_tokens[i + 1]
                    for i, token in enumerate(arch_tokens[:-1])
                    if token == "-arch"
                ]
                if archs:
                    configure_cmd.append(f"-DCMAKE_OSX_ARCHITECTURES={';'.join(dict.fromkeys(archs))}")

            configure_cmd.append(ext.sourcedir)
            subprocess.check_call(configure_cmd, cwd=build_temp)  # noqa: S603,S607
            self._configured = True

        # Build the specific CMake target
        build_cmd = [
            "cmake",
            "--build",
            ".",
            "--target",
            ext.target,
            "--config",
            cfg,
        ]
        subprocess.check_call(build_cmd, cwd=build_temp)  # noqa: S603,S607

        # CMake knows the actual ABI suffix and configuration-specific directory.
        target_file = build_temp / "CMakeFiles" / f"{ext.target}-{cfg}.path"
        built_path = Path(target_file.read_text(encoding="utf-8"))

        # Ensure destination directory exists
        extdir.mkdir(parents=True, exist_ok=True)

        # Copy to the exact expected python extension path (including ABI suffix)
        shutil.copy2(built_path, ext_fullpath)
        self.announce(f"Copied {built_path.name} -> {ext_fullpath}", level=3)


if __name__ == "__main__":
    # nanobind's STABLE_ABI macro only enables Limited API on Python ≥3.12.
    # Mirror that here so wheel tag (cp312-abi3) and .abi3.so suffix only
    # turn on for builds where the produced binary is actually Limited-API.
    use_limited_api = sys.version_info >= (3, 12)
    setup_options: dict = {}
    if use_limited_api:
        setup_options["bdist_wheel"] = {"py_limited_api": "cp312"}

    setup(
        long_description=pypi_readme(),
        long_description_content_type="text/markdown",
        ext_modules=[
            # Place _cripser, which computes both constructions, inside the
            # "cripser" package
            CMakeExtension("cripser._cripser", target="_cripser", py_limited_api=use_limited_api),
        ],
        cmdclass={"build_ext": CMakeBuild},
        options=setup_options,
    )
