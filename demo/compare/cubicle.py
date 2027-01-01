# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""Adapters for Cubicle and the cuCube 2D CUDA pipeline."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np


def prepare_cubicle(software: Path, work: Path, values: np.ndarray):
    if values.ndim not in (2, 3) or values.dtype != np.uint8 or values.size == 0:
        raise ValueError("Cubicle requires a nonempty 2D or 3D uint8 image")
    build = software / "cubicle" / "build"
    name = "Cubicle.exe" if os.name == "nt" else "Cubicle"
    binary = build / name
    if not binary.is_file():
        binary = build / "Release" / name
    if not binary.is_file():
        raise FileNotFoundError(f"Build Cubicle in {build}")

    # The default 3D build represents a 2D image by one voxel of thickness.
    shape = values.shape if values.ndim == 3 else (*values.shape, 1)
    raw = work / "image.raw"
    with raw.open("wb") as stream:
        if max(shape) <= 255:
            stream.write(bytes(shape))
        values.tofile(stream)  # Cubicle's last axis varies fastest.
        if max(shape) > 255 and np.prod(values.flat[:3], dtype=np.int64) == values.size - 3:
            # Without a header, Cubicle can mistake the first three values for
            # its byte-sized dimensions. A trailing byte disambiguates file
            # length; Cubicle reads exactly the supplied number of voxels.
            stream.write(b"\x00")
    command = [str(binary), "-f", raw.name, "-s", " ".join(map(str, shape)), "-p", "1"]
    if shape[0] < 4:
        command.extend(["-c", "1"])  # Its default chunk count is height // 4.

    def read_pairs():
        output = work / "image.raw_pairs.txt"
        if not output.is_file():
            raise RuntimeError("Cubicle did not produce image.raw_pairs.txt")
        if output.stat().st_size == 0:
            return np.empty((0, 3))
        return np.loadtxt(output, ndmin=2)

    return command, read_pairs


def prepare_cocube(software: Path, work: Path, values: np.ndarray):
    if values.ndim != 2 or min(values.shape) < 2 or values.dtype != np.uint8:
        raise ValueError("cuCube requires a 2D uint8 image of at least 2 by 2")
    source = software / "cocube" / "2d"
    if not (source / "persistence_gpu.py").is_file():
        raise FileNotFoundError(f"cuCube 2D source missing from {source}")
    try:
        import torch
    except ImportError as exc:
        raise FileNotFoundError("cuCube requires PyTorch with CUDA") from exc
    if not torch.cuda.is_available():
        raise FileNotFoundError("cuCube requires a CUDA-capable GPU and CUDA-enabled PyTorch")
    from torch.utils.cpp_extension import CUDA_HOME, is_ninja_available

    if not CUDA_HOME or not is_ninja_available():
        raise FileNotFoundError("cuCube requires the CUDA toolkit and ninja for its PyTorch extension")

    np.save(work / "image.npy", values)
    command = [sys.executable, str(Path(__file__).resolve()), str(source)]

    def read_pairs():
        output = work / "pairs.npy"
        if not output.is_file():
            raise RuntimeError("cuCube did not produce pairs.npy")
        return np.load(output, allow_pickle=False)

    return command, read_pairs


def _run_cucube(source: str):
    import torch

    # Import the current upstream implementation, whose extension loads at import.
    sys.path.insert(0, source)
    from persistence_gpu import _LUT, module

    image = torch.from_numpy(np.load("image.npy"))
    image = image.to(device="cuda", dtype=torch.float32).contiguous()
    parents_s, parents_v, edges, endpoints = module.fill_and_pair(image, _LUT)
    primal, dual, vertices, vertex_index, squares, square_index, edge_values = module.build_graphs(
        image, parents_s, parents_v, edges, endpoints
    )
    h0_birth, h0_death, h1_birth, h1_death = module.compute_persistence(
        primal, dual, edge_values, vertices, vertex_index, squares, square_index
    )
    intervals = []
    for dim, birth, death in [(0, h0_birth, h0_death), (1, h1_birth, h1_death)]:
        columns = (np.full(birth.numel(), dim), birth.cpu().numpy(), death.cpu().numpy())
        intervals.append(np.column_stack(columns))
    np.save("pairs.npy", np.concatenate(intervals))


if __name__ == "__main__":
    _run_cucube(sys.argv[1])
