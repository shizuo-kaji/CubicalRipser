# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""PyTorch integration for differentiable CubicalRipser computations.

The backward pass treats creator/destroyer assignments as fixed and routes
gradients from birth/death values to their corresponding voxel locations.
"""

from __future__ import annotations

import operator
from typing import Sequence, Tuple

import numpy as np
import torch

from ._cripser import eulerCurve, eulerGradient  # type: ignore
from .utils import _INF_CUTOFF, compute_ph, finite_lifetimes as finite_lifetimes


def _check_mps_shape(shape: Sequence[int]) -> None:
    # Input coordinates are zero-based. Beyond 2**24 some consecutive
    # integers cannot be represented in the float32 result on Metal.
    if any(n > (1 << 24) + 1 for n in shape):
        raise ValueError("MPS cannot represent all coordinates of this shape in float32")


def _to_device(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    # Metal cannot stage a double tensor, even for a combined dtype+device cast.
    if device.type == "mps":
        tensor = tensor.float()
    return tensor.to(device=device)


def _endpoint_indices(
    values: np.ndarray, coords: np.ndarray, shape: Sequence[int]
) -> tuple[np.ndarray, np.ndarray]:
    # Keep each coordinate column contiguous for the bounds and stride calculations.
    coords = np.rint(coords, order="F").astype(np.int64, copy=False)
    valid = (np.abs(values) < _INF_CUTOFF) & np.all((coords >= 0) & (coords < shape), axis=1)
    indices = np.ravel_multi_index(coords.T, shape, mode="clip").astype(np.int64, copy=False)
    indices[~valid] = 0
    return indices, valid


class _ComputePHTorch(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: torch.autograd.function.FunctionCtx,
        arr: torch.Tensor,
        filtration: str,
        maxdim: int,
        top_dim: bool,
        embedded: bool,
        location: str,
        periodic: bool | Sequence[bool],
        n_threads: int,
        threshold: float | None,
        critical: bool,
        coeff: int,
    ) -> torch.Tensor:
        if arr.ndim < 1 or arr.ndim > 4:
            raise ValueError(f"Expected 1D-4D tensor, got shape {tuple(arr.shape)}")
        if not arr.is_floating_point():
            raise TypeError(f"Expected floating point tensor, got dtype {arr.dtype}")

        if arr.device.type == "mps":
            _check_mps_shape(arr.shape)
        if arr.dtype == torch.float32:
            arr_np = arr.detach().cpu().numpy()
        elif arr.device.type == "mps":
            arr_np = arr.detach().cpu().float().numpy()
        else:
            arr_np = arr.detach().to(device="cpu", dtype=torch.float64).numpy()
        ph_np = compute_ph(
            arr_np,
            filtration=filtration,
            maxdim=maxdim,
            top_dim=top_dim,
            embedded=embedded,
            location=location,
            periodic=periodic,
            n_threads=n_threads,
            threshold=threshold,
            critical=critical,
            coeff=coeff,
        )
        if ctx.needs_input_grad[0]:
            # Low-dimensional tables reserve three columns for each endpoint.
            death_start = 3 + max(3, arr.ndim)
            birth_lin_np, birth_mask_np = _endpoint_indices(
                ph_np[:, 1], ph_np[:, 3 : 3 + arr.ndim], arr.shape
            )
            death_lin_np, death_mask_np = _endpoint_indices(
                ph_np[:, 2], ph_np[:, death_start : death_start + arr.ndim], arr.shape
            )
            birth_lin = torch.from_numpy(birth_lin_np).to(device=arr.device)
            death_lin = torch.from_numpy(death_lin_np).to(device=arr.device)
            birth_mask = torch.from_numpy(birth_mask_np).to(device=arr.device)
            death_mask = torch.from_numpy(death_mask_np).to(device=arr.device)
            ctx.save_for_backward(birth_lin, death_lin, birth_mask, death_mask)

        # Embedded input enters at -arr. The dual top-dimension path
        # already swaps the endpoints and maps them back to this filtration.
        ctx.endpoint_sign = -1 if embedded else 1
        ctx.input_shape = tuple(arr.shape)
        ctx.input_dtype = arr.dtype
        return _to_device(torch.from_numpy(ph_np), arr.device)

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: torch.autograd.function.FunctionCtx, grad_output: torch.Tensor
    ) -> Tuple[torch.Tensor | None, ...]:
        others = (None,) * (len(ctx.needs_input_grad) - 1)
        if not ctx.needs_input_grad[0]:
            return (None, *others)

        birth_lin, death_lin, birth_mask, death_mask = ctx.saved_tensors
        total_size = int(np.prod(ctx.input_shape))
        grad_input_flat = torch.zeros(
            total_size,
            dtype=ctx.input_dtype,
            device=grad_output.device,
        )

        if grad_output.numel() > 0:
            grad_birth = grad_output[:, 1].to(dtype=ctx.input_dtype)
            grad_death = grad_output[:, 2].to(dtype=ctx.input_dtype)
            # Invalid endpoints already index voxel zero. Mask their values
            # before accumulation, without synchronizing on a device scalar
            # or materializing variable-length arrays of valid indices.
            grad_input_flat.index_add_(
                0, birth_lin, torch.where(birth_mask, grad_birth, 0.0), alpha=ctx.endpoint_sign
            )
            grad_input_flat.index_add_(
                0, death_lin, torch.where(death_mask, grad_death, 0.0), alpha=ctx.endpoint_sign
            )

        grad_input = grad_input_flat.reshape(ctx.input_shape)
        return (grad_input, *others)


def _image_on_cpu(arr: torch.Tensor) -> np.ndarray:
    # float32 holds every value of the narrower types.
    image = arr.detach().cpu()
    return (image if image.dtype == torch.float64 else image.float()).numpy()


class _EulerCurveTorch(torch.autograd.Function):
    """The curve of `image`, the values of `arr` on the CPU, as a function of `arr`."""

    @staticmethod
    def forward(ctx, arr, image, grid, average, options, dtype):  # type: ignore[override]
        curve = torch.from_numpy(eulerCurve(image, grid, average=average, **options))
        # The image can share its memory with `arr`: saving `arr` detects a later change.
        ctx.save_for_backward(arr)
        ctx.grid, ctx.options = grid, options
        return curve.to(dtype=dtype).to(device=arr.device)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):  # type: ignore[override]
        arr, = ctx.saved_tensors
        weight = grad_output.cpu().double().numpy()
        gradient = torch.from_numpy(
            eulerGradient(_image_on_cpu(arr), ctx.grid, weight, **ctx.options))
        return (gradient.to(dtype=arr.dtype).to(device=arr.device), *(None,) * 5)


def compute_ph_torch(
    arr: torch.Tensor,
    *,
    filtration: str = "V",
    maxdim: int = 3,
    top_dim: bool = False,
    embedded: bool = False,
    location: str = "yes",
    periodic: bool | Sequence[bool] = False,
    n_threads: int = 0,
    threshold: float | None = None,
    critical: bool = True,
    coeff: int = 2,
) -> torch.Tensor:
    """Compute PH using CubicalRipser and expose a differentiable torch output.

    ``periodic`` computes on a torus along all (``True``) or the selected axes,
    ``n_threads`` and ``critical`` choose the workers and the computation of
    3D/4D input, ``threshold`` the filtration value to stop at, and ``coeff``
    the prime p of the coefficients F_p, as in :func:`cripser.compute_ph`.

    Notes
    - Forward uses the CPU NumPy backend internally. The table uses float64
      except on MPS, where the device supports float32 and the embedded
      boundary value -DBL_MAX becomes negative infinity.
    - Backward propagates gradients only through birth/death columns.
    - Embedded endpoints use the derivative of the negated input.
    - A death at ``threshold`` is a constant and gets no gradient.
    - Pairing changes are discrete; gradients are piecewise defined.
    """
    filt = filtration.upper()
    if filt not in {"V", "T"}:
        raise ValueError(f"filtration must be 'V' or 'T', got {filtration!r}")
    # Function.forward runs with grad disabled even during training. Check
    # here so no_grad/inference avoid building and copying endpoint indices.
    if not torch.is_grad_enabled():
        arr = arr.detach()
    return _ComputePHTorch.apply(
        arr, filt, int(maxdim), bool(top_dim), bool(embedded), location, periodic,
        int(n_threads), threshold, bool(critical), operator.index(coeff),
    )
