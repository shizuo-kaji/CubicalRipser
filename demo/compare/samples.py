# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""File-backed inputs shared by the comparison commands."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


_BONSAI_STRIDES = {"bonsai128": 2, "bonsai256": 1}


def prepare_sample(path: Path, sample_dir: Path, *, allow_registry: bool = False) -> Path:
    """Return an existing path, or create a recognized volume under the sample directory."""
    if path.exists():
        return path
    if (path.suffix != ".npy" or path.resolve().parent != sample_dir.resolve()
            or (path.stem not in _BONSAI_STRIDES and not allow_registry)):
        raise FileNotFoundError(f"Sample dataset not found: {path}")

    from cripser import datasets

    name = "bonsai" if path.stem in _BONSAI_STRIDES else path.stem
    if name not in datasets.VOLUMES:
        raise FileNotFoundError(f"Sample dataset not found: {path}")
    volume = datasets.fetch(name)
    stride = _BONSAI_STRIDES.get(path.stem, 1)
    values = volume[(slice(None, None, stride),) * volume.ndim]
    path.parent.mkdir(parents=True, exist_ok=True)
    # A directory scan for .npy files must only find completed downloads.
    with TemporaryDirectory(dir=path.parent) as stage:
        staged = Path(stage) / "volume.part"
        with staged.open("wb") as out:
            np.save(out, values)
        staged.replace(path)
    print(f"Created {path} from cripser.datasets.fetch({name!r})", file=sys.stderr)
    return path
