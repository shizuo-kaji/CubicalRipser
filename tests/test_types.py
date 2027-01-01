# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""The type hints that the package ships (py.typed)."""

import ast
import re
from pathlib import Path

import cripser

PACKAGE = Path(cripser.__file__).parent


def test_stub_matches_the_extension():
    assert (PACKAGE / "py.typed").is_file()
    stub = ast.parse((PACKAGE / "_cripser.pyi").read_text(encoding="utf-8"))
    for name in ("computePH", "computePH_T", "computeZigzag", "eulerCurve", "eulerGradient",
                 "bettiNumbers", "persistenceImageFactors", "landscapeCandidates"):
        declared = [node.args for node in stub.body
                    if isinstance(node, ast.FunctionDef) and node.name == name]
        assert declared, name
        # Every parameter can be given by position in some variant.
        assert not name.startswith("computePH") or sum(not args.kwonlyargs for args in declared) == 3
        for signature, _, _ in getattr(cripser._cripser, name).__nb_signature__:
            parameters = re.findall(r"(\w+): (?=\w)", re.sub(r"\[[^]]*\]", "", signature))
            for args in declared:
                assert [a.arg for a in args.args + args.kwonlyargs] == parameters, name


def test_lazy_attributes_are_declared():
    module = ast.parse((PACKAGE / "__init__.py").read_text(encoding="utf-8"))
    block, = (node for node in module.body if isinstance(node, ast.If)
              and getattr(node.test, "id", None) == "_TYPE_CHECKING")
    declared = {alias.name for node in block.body for alias in node.names}
    assert declared == set(cripser._OPTIONAL_MODULES)
