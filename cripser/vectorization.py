# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""Persistent-homology vectorization utilities."""

from __future__ import annotations

import math
import operator
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, Iterable, Literal, Sequence

import numpy as np

from ._cripser import persistenceImageFactors  # type: ignore
from .utils import _INF_CUTOFF, _is_tensor, _numpy_table

# Pairs per block when accumulating persistence-image kernels, which bounds the memory.
_PI_CHUNK = 65536
_TABLE_CHUNK = 262144
_HISTOGRAM_DENSE_MAX_SLOTS = 1 << 25
_PI_TORCH_FN: Any = None
if TYPE_CHECKING:
    import torch

LocationMode = Literal["birth", "death"]



def _infer_image_shape(
    image_shape: Sequence[int] | None,
    reference_volume: np.ndarray | Sequence[float] | None,
) -> tuple[int, ...]:
    if image_shape is not None:
        shape = tuple(int(v) for v in image_shape)
    elif reference_volume is not None:
        shape = tuple(int(v) for v in np.asarray(reference_volume).shape)
    else:
        raise ValueError("Provide either `image_shape` or `reference_volume`.")
    if len(shape) < 1:
        raise ValueError("`image_shape` must contain at least one spatial axis.")
    if any(v <= 0 for v in shape):
        raise ValueError("All spatial dimensions in `image_shape` must be > 0.")
    return shape


def _validate_resolved_ranges(
    b_min: float,
    b_max: float,
    l_min: float,
    l_max: float,
    *,
    name: str,
) -> tuple[tuple[float, float], tuple[float, float]]:
    if not np.isfinite([b_min, b_max, l_min, l_max]).all():
        raise ValueError(f"{name} ranges must be finite.")
    if b_min == b_max or l_min == l_max:
        raise ValueError(f"{name} ranges must have non-zero span.")
    if b_min > b_max or l_min > l_max:
        raise ValueError(f"{name} ranges must satisfy min <= max.")
    return (b_min, b_max), (l_min, l_max)


def _around(value: float, length: float) -> tuple[float, float]:
    """The range of births when all are equal, for example in a binary image."""
    return value - 0.5 * length, value + 0.5 * length


def _resolve_ranges(
    births: np.ndarray | torch.Tensor,
    lifetimes: np.ndarray | torch.Tensor,
    *,
    birth_range: tuple[float, float] | None,
    life_range: tuple[float, float] | None,
    quantile_range: tuple[float, float],
    range_name: str = "Histogram",
) -> tuple[tuple[float, float], tuple[float, float]]:
    if len(births) == 0 or len(lifetimes) == 0:
        if birth_range is None or life_range is None:
            raise ValueError(f"No finite PH pairs available to estimate {range_name.lower()} ranges.")
    else:
        q_low, q_high = quantile_range
        if not (0.0 <= q_low < q_high <= 1.0):
            raise ValueError("`quantile_range` must satisfy 0 <= low < high <= 1.")

    def bounds(values, explicit):
        if explicit is not None:
            return float(explicit[0]), float(explicit[1])
        if _is_tensor(values):  # torch.quantile takes at most 2**24 values.
            values = values.detach().cpu().double().numpy()
        lo, hi = np.quantile(values, quantile_range)
        return float(lo), float(hi)

    b_min, b_max = bounds(births, birth_range)
    l_min, l_max = bounds(lifetimes, life_range)
    if life_range is None and l_min == l_max:  # for example in a binary image
        l_min, l_max = 0.0, l_max or 1.0
    if birth_range is None and b_min == b_max:
        b_min, b_max = _around(b_min, l_max - l_min)
    return _validate_resolved_ranges(b_min, b_max, l_min, l_max, name=range_name)


def _image_settings(
    births: np.ndarray | torch.Tensor,
    lifetimes: np.ndarray | torch.Tensor,
    *,
    birth_range: tuple[float, float] | None = None,
    life_range: tuple[float, float] | None = None,
    quantile_range: tuple[float, float] | None = None,
    sigma: float | None = None,
) -> tuple[tuple[float, float], tuple[float, float], float]:
    """Fill in the ranges and the kernel width of a persistence image."""
    if quantile_range is not None:
        birth_range, life_range = _resolve_ranges(
            births, lifetimes, birth_range=birth_range, life_range=life_range,
            quantile_range=quantile_range, range_name="Persistence-image",
        )
    elif birth_range is None or life_range is None:
        if len(births) == 0:
            raise ValueError("No finite PH pairs available to estimate persistence-image ranges.")
        b_min, b_max = float(births.min()), float(births.max())
        if life_range is None:
            # Every lifetime can be 0, for example in a zigzag of one frame.
            life_range = (0.0, float(lifetimes.max()) or (b_max - b_min) or 1.0)
        if birth_range is None:
            if b_min == b_max:
                b_min, b_max = _around(b_min, float(life_range[1]) - float(life_range[0]))
            birth_range = (b_min, b_max)
    (b_min, b_max), (l_min, l_max) = _validate_resolved_ranges(
        float(birth_range[0]), float(birth_range[1]),
        float(life_range[0]), float(life_range[1]), name="Persistence-image",
    )
    if sigma is None:
        sigma = max(b_max - b_min, l_max - l_min) / 8.0
    return (b_min, b_max), (l_min, l_max), float(sigma)


def _lifetime_outside(births, lifetimes, birth_range, life_range) -> float:
    """Share of the total lifetime in intervals outside the ranges."""
    total = float(lifetimes.sum())
    if total <= 0:
        return 0.0
    outside = (
        (births < birth_range[0]) | (births > birth_range[1])
        | (lifetimes < life_range[0]) | (lifetimes > life_range[1])
    )
    return float(lifetimes[outside].sum()) / total


def _interior_edges(value_range: tuple[float, float], n_bins: int) -> np.ndarray:
    # Use interior split points so values in [min, max] are spread across bins.
    if n_bins <= 1:
        return np.empty((0,), dtype=np.float64)
    lo, hi = value_range
    return np.linspace(lo, hi, n_bins + 1, dtype=np.float64)[1:-1]


def _validate_homology_dims(
    homology_dims: Sequence[int] | None,
    *,
    default_dims: Sequence[int],
) -> tuple[int, ...]:
    if homology_dims is None:
        dims = tuple(int(d) for d in default_dims)
        if len(dims) == 0:
            return (0,)
        return dims

    dims = tuple(int(d) for d in homology_dims)
    if len(dims) == 0:
        raise ValueError("`homology_dims` must not be empty.")
    if len(set(dims)) != len(dims):
        raise ValueError("`homology_dims` must not contain duplicates.")
    return dims


def _resolve_torch_float_dtype(
    dtype: Any | None,
    *,
    fallback: "torch.dtype",
) -> "torch.dtype":
    import torch

    if dtype is None:
        resolved = fallback
    elif isinstance(dtype, torch.dtype):
        resolved = dtype
    else:
        np_dtype = np.dtype(dtype)
        mapping = {
            np.dtype(np.float16): torch.float16,
            np.dtype(np.float32): torch.float32,
            np.dtype(np.float64): torch.float64,
        }
        if np_dtype not in mapping:
            raise TypeError("`dtype` must be a floating torch or numpy dtype.")
        resolved = mapping[np_dtype]

    if resolved not in {torch.float16, torch.float32, torch.float64, torch.bfloat16}:
        raise TypeError("`dtype` must be a floating torch dtype.")
    return resolved


def _numpy_table_3col(
    ph: np.ndarray | Sequence[Sequence[float]] | "torch.Tensor",
) -> np.ndarray:
    """The first three columns `[dim, birth, death]` as a float64 array, without gradient."""
    if _is_tensor(ph):
        if not ph.is_floating_point():
            raise TypeError(f"Expected floating-point PH tensor, got dtype {ph.dtype}.")
        if ph.ndim != 2 or ph.shape[1] < 3:
            raise ValueError("`ph` must be a 2D array with at least 3 columns.")
        return ph[:, :3].detach().cpu().double().numpy()
    arr = np.asarray(ph)
    if arr.ndim != 2 or arr.shape[1] < 3:
        raise ValueError("`ph` must be a 2D array with at least 3 columns.")
    return np.asarray(arr[:, :3], dtype=np.float64)


def _dim_mask(dims_raw: np.ndarray, dim: int) -> np.ndarray:
    """Finite entries of `dims_raw` whose truncated int64 value equals `dim`."""
    if -(1 << 52) < dim < (1 << 52):
        if dim > 0:
            return (dims_raw >= float(dim)) & (dims_raw < float(dim + 1))
        if dim == 0:
            return (dims_raw > -1.0) & (dims_raw < 1.0)
        return (dims_raw > float(dim - 1)) & (dims_raw <= float(dim))
    in_i64 = (dims_raw >= -9223372036854775808.0) & (dims_raw < 9223372036854775808.0)
    out = np.zeros(dims_raw.shape, dtype=bool)
    if np.any(in_i64):
        out[in_i64] = dims_raw[in_i64].astype(np.int64) == dim
    return out


def _in_dims_mask(dims_raw: np.ndarray, dims: Sequence[int]) -> np.ndarray:
    """Finite entries of `dims_raw` whose truncated int64 value lies in `dims`."""
    if len(dims) == 1:
        return _dim_mask(dims_raw, dims[0])
    lo, hi = min(dims), max(dims)
    if hi - lo + 1 == len(dims) and -(1 << 52) < lo and hi < (1 << 52):
        lower = (dims_raw >= float(lo)) if lo > 0 else (dims_raw > float(lo - 1))
        upper = (dims_raw < float(hi + 1)) if hi >= 0 else (dims_raw <= float(hi))
        return lower & upper
    mask = _dim_mask(dims_raw, dims[0]).copy()
    for d in dims[1:]:
        mask |= _dim_mask(dims_raw, d)
    return mask


def _default_dims_from_numpy(
    dims_raw: np.ndarray,
    mask: np.ndarray | None = None,
) -> tuple[int, ...]:
    found: set[int] = set()
    seen_small = 0
    n = dims_raw.shape[0]
    for start in range(0, n, _TABLE_CHUNK):
        stop = min(n, start + _TABLE_CHUNK)
        blk = dims_raw[start:stop]
        keep = (blk >= -9223372036854775808.0) & (blk < 9223372036854775808.0)
        if mask is not None:
            keep = keep & mask[start:stop]
        if not np.any(keep):
            continue
        vals = blk[keep].astype(np.int64)
        lo, hi = int(vals.min()), int(vals.max())
        if 0 <= lo and hi < 64:
            for d in np.flatnonzero(np.bincount(vals)).tolist():
                seen_small |= 1 << d
        else:
            found.update(np.unique(vals).tolist())
    for d in range(64):
        if (seen_small >> d) & 1:
            found.add(d)
    return tuple(sorted(found)) if found else (0,)


def _default_dims_from_torch(dims_raw: "torch.Tensor") -> tuple[int, ...]:
    import torch

    in_i64 = (dims_raw >= -9223372036854775808.0) & (dims_raw < 9223372036854775808.0)
    if not bool(torch.any(in_i64)):
        return (0,)
    return tuple(
        int(v)
        for v in torch.unique(dims_raw[in_i64].to(dtype=torch.int64)).detach().cpu().tolist()
    )


def _work_precision(values: "torch.Tensor") -> "torch.Tensor":
    # Sums over many pairs need float64, which Metal does not have.
    return values.float() if values.device.type == "mps" else values.double()


def _lifetime_weights(lifetimes: "torch.Tensor", power: float) -> "torch.Tensor":
    """`lifetimes ** power`, without the infinite derivative at 0 for powers below 1."""
    # Not clamp: since PyTorch 2.14 it gives 0 itself no gradient.
    lifetimes = lifetimes.masked_fill(lifetimes < 0, 0.0)
    if not 0 < power < 1:
        return lifetimes.pow(power)
    zero = lifetimes == 0
    return lifetimes.masked_fill(zero, 1.0).pow(power).masked_fill(zero, 0.0)


def _sums_at(index: np.ndarray, values, size: int):
    """Sum `values`, an array or a tensor, by their `index` in `range(size)`."""
    if isinstance(values, np.ndarray):
        return np.bincount(index, weights=values, minlength=size)
    import torch

    index = torch.from_numpy(index).to(device=values.device)
    return values.new_zeros(size).index_add(0, index, values)


def _parse_numpy_table(
    ph: np.ndarray | Sequence[Sequence[float]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Raw and integer dimensions, births, lifetimes, and the mask of finite rows."""
    table = np.asarray(ph, dtype=np.float64)
    if table.ndim != 2 or table.shape[1] < 3:
        raise ValueError("`ph` must be a 2D array with at least 3 columns.")
    dims_raw, births, deaths = table[:, 0], table[:, 1], table[:, 2]
    dim_finite = np.isfinite(dims_raw)
    # The core writes infinite values as DBL_MAX and -DBL_MAX.
    finite = dim_finite & (np.abs(births) < _INF_CUTOFF) & (np.abs(deaths) < _INF_CUTOFF)
    with np.errstate(over="ignore", invalid="ignore"):
        lifetimes = deaths - births
    return dims_raw, np.where(dim_finite, dims_raw, 0).astype(np.int64), births, lifetimes, finite


def _gaussians(values, centers, sigma: float):
    """One row per value: the kernel at every center, for NumPy arrays and tensors."""
    exponents = -0.5 * ((values[:, None] - centers[None, :]) / sigma) ** 2
    return np.exp(exponents) if isinstance(exponents, np.ndarray) else exponents.exp()


def _persistence_image_numpy(
    ph: np.ndarray | Sequence[Sequence[float]],
    *,
    homology_dims: Sequence[int] | None,
    n_birth_bins: int,
    n_life_bins: int,
    birth_range: tuple[float, float] | None,
    life_range: tuple[float, float] | None,
    quantile_range: tuple[float, float] | None,
    sigma: float | None,
    weight_power: float,
    drop_nonfinite: bool,
    normalize: bool,
    dtype: Any | None,
    return_metadata: bool,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    table = _numpy_table_3col(ph)
    dims_raw, births, deaths = table[:, 0], table[:, 1], table[:, 2]
    finite_mask = (
        np.isfinite(dims_raw)
        & (np.abs(births) < _INF_CUTOFF)
        & (np.abs(deaths) < _INF_CUTOFF)
    )
    homology_dims_tuple = _validate_homology_dims(
        homology_dims,
        default_dims=(
            ()
            if homology_dims is not None
            else _default_dims_from_numpy(dims_raw, finite_mask if drop_nonfinite else None)
        ),
    )
    valid = finite_mask & _in_dims_mask(dims_raw, homology_dims_tuple)
    has_valid = bool(valid.any())

    # Without an interval in these dimensions the image is zero; its ranges are those of the others.
    ranged_is_valid = False
    if birth_range is None or life_range is None or quantile_range is not None:
        ranged = valid if has_valid else finite_mask
        ranged_is_valid = has_valid
        ranged_births = births[ranged]
        ranged_lifetimes = deaths[ranged] - ranged_births
    else:
        ranged_births = births[:0]
        ranged_lifetimes = deaths[:0]
    (b_min, b_max), (l_min, l_max), sigma = _image_settings(
        ranged_births,
        ranged_lifetimes,
        birth_range=birth_range,
        life_range=life_range,
        quantile_range=quantile_range,
        sigma=sigma,
    )

    birth_centers = np.linspace(b_min, b_max, n_birth_bins, dtype=np.float64)
    life_centers = np.linspace(l_min, l_max, n_life_bins, dtype=np.float64)

    image = np.zeros((len(homology_dims_tuple), n_life_bins, n_birth_bins), dtype=np.float64)
    chunk = max(1, int(_PI_CHUNK))
    out_birth: np.ndarray | None = None
    out_life: np.ndarray | None = None
    wp = float(weight_power)
    for channel, dim in enumerate(homology_dims_tuple):
        mask = finite_mask & _dim_mask(dims_raw, dim)
        births_c = births[mask]
        n_c = births_c.shape[0]
        if n_c == 0:
            continue
        lifes_c = deaths[mask] - births_c
        need_rows = min(chunk, n_c)
        if out_birth is None or out_birth.shape[0] < need_rows:
            out_birth = np.empty((need_rows, n_birth_bins), dtype=np.float64)
            out_life = np.empty((need_rows, n_life_bins), dtype=np.float64)
        assert out_life is not None
        for start in range(0, n_c, chunk):
            stop = min(n_c, start + chunk)
            m = stop - start
            ob = out_birth[:m]
            ol = out_life[:m]
            persistenceImageFactors(
                births_c[start:stop],
                lifes_c[start:stop],
                birth_centers,
                life_centers,
                sigma,
                wp,
                ob,
                ol,
            )
            image[channel] += ol.T @ ob

    if normalize:
        sums = image.sum(axis=(1, 2), keepdims=True)
        image = np.divide(image, sums, out=image, where=sums > 0)

    out_dtype = np.dtype(np.float32 if dtype is None else dtype)
    image = image.astype(out_dtype, copy=False)

    if not return_metadata:
        return image

    if has_valid:
        if ranged_is_valid:
            valid_births, valid_lifetimes = ranged_births, ranged_lifetimes
        else:
            valid_births = births[valid]
            valid_lifetimes = deaths[valid] - valid_births
        outside_share = _lifetime_outside(
            valid_births, valid_lifetimes, (b_min, b_max), (l_min, l_max)
        )
    else:
        outside_share = 0.0

    metadata = {
        "homology_dims": homology_dims_tuple,
        "n_birth_bins": int(n_birth_bins),
        "n_life_bins": int(n_life_bins),
        "birth_range": (b_min, b_max),
        "life_range": (l_min, l_max),
        "birth_centers": birth_centers,
        "life_centers": life_centers,
        "sigma": float(sigma),
        "weight_power": float(weight_power),
        "drop_nonfinite": bool(drop_nonfinite),
        "normalize": bool(normalize),
        "n_input_pairs": int(dims_raw.shape[0]),
        "n_finite_pairs": int(finite_mask.sum()),
        "n_counted_pairs": int(valid.sum()),
        "lifetime_outside": outside_share,
    }
    return image, metadata


def _without_autocast(device_type: str):
    """Keep matrix products in the precision of their factors under `torch.autocast`."""
    import torch

    try:
        return torch.autocast(device_type=device_type, enabled=False)
    except RuntimeError:  # a device without autocast
        return nullcontext()


def _get_pi_torch_fn():
    global _PI_TORCH_FN
    if _PI_TORCH_FN is not None:
        return _PI_TORCH_FN
    import torch

    class _PersistenceImageChannel(torch.autograd.Function):
        generate_vmap_rule = True

        @staticmethod
        def forward(births_c, lifes_c, weights_c, birth_centers, life_centers, sigma, chunk):
            total = births_c.new_zeros((life_centers.shape[0], birth_centers.shape[0]))
            with _without_autocast(births_c.device.type):
                for b_blk, l_blk, w_blk in zip(
                    births_c.split(chunk), lifes_c.split(chunk), weights_c.split(chunk)
                ):
                    rows = w_blk[:, None] * _gaussians(l_blk, life_centers, sigma)
                    total = total + rows.T @ _gaussians(b_blk, birth_centers, sigma)
            return total

        @staticmethod
        def setup_context(ctx, inputs, output):
            births_c, lifes_c, weights_c, birth_centers, life_centers, sigma, chunk = inputs
            ctx.sigma = sigma
            ctx.chunk = chunk
            if any(ctx.needs_input_grad[:3]):
                ctx.save_for_backward(births_c, lifes_c, weights_c, birth_centers, life_centers)
            ctx.save_for_forward(births_c, lifes_c, weights_c, birth_centers, life_centers)

        @staticmethod
        def backward(ctx, grad_out):
            births_c, lifes_c, weights_c, birth_centers, life_centers = ctx.saved_tensors
            sigma = ctx.sigma
            chunk = ctx.chunk
            if births_c.numel() == 0:
                zero = births_c.new_zeros(0)
                return zero, zero, zero, None, None, None, None
            gb_parts, gl_parts, gw_parts = [], [], []
            with _without_autocast(births_c.device.type):
                grad_out_t = grad_out.T
                for b_blk, l_blk, w_blk in zip(
                    births_c.split(chunk), lifes_c.split(chunk), weights_c.split(chunk)
                ):
                    ub = (birth_centers[None, :] - b_blk[:, None]) / sigma
                    b_fac = (-0.5 * (ub ** 2)).exp()
                    ul = (life_centers[None, :] - l_blk[:, None]) / sigma
                    l_fac = (-0.5 * (ul ** 2)).exp()
                    rows = w_blk[:, None] * l_fac
                    gw_parts.append(((l_fac @ grad_out) * b_fac).sum(dim=1))
                    gb_parts.append((((rows @ grad_out) * (b_fac * ub)) / sigma).sum(dim=1))
                    gl_parts.append((((b_fac @ grad_out_t) * (rows * ul)) / sigma).sum(dim=1))
            if len(gb_parts) == 1:
                return gb_parts[0], gl_parts[0], gw_parts[0], None, None, None, None
            return (
                torch.cat(gb_parts),
                torch.cat(gl_parts),
                torch.cat(gw_parts),
                None,
                None,
                None,
                None,
            )

        @staticmethod
        def jvp(ctx, db, dl, dw, _dbc, _dlc, _dsigma, _dchunk):
            births_c, lifes_c, weights_c, birth_centers, life_centers = ctx.saved_for_forward
            sigma = ctx.sigma
            chunk = ctx.chunk
            out = births_c.new_zeros((life_centers.shape[0], birth_centers.shape[0]))
            n = births_c.shape[0]
            if n == 0:
                return out
            with _without_autocast(births_c.device.type):
                for start in range(0, n, chunk):
                    stop = min(n, start + chunk)
                    b_blk = births_c[start:stop]
                    l_blk = lifes_c[start:stop]
                    w_blk = weights_c[start:stop]
                    ub = (birth_centers[None, :] - b_blk[:, None]) / sigma
                    b_fac = (-0.5 * (ub ** 2)).exp()
                    ul = (life_centers[None, :] - l_blk[:, None]) / sigma
                    l_fac = (-0.5 * (ul ** 2)).exp()
                    d_l_fac = 0.0 if dl is None else ((l_fac * ul) / sigma) * dl[start:stop, None]
                    d_b_fac = 0.0 if db is None else ((b_fac * ub) / sigma) * db[start:stop, None]
                    dw_blk = 0.0 if dw is None else dw[start:stop, None]
                    d_rows = dw_blk * l_fac + w_blk[:, None] * d_l_fac
                    out = out + d_rows.T @ b_fac + (w_blk[:, None] * l_fac).T @ d_b_fac
            return out

    _PI_TORCH_FN = _PersistenceImageChannel
    return _PI_TORCH_FN


def _persistence_image_torch(
    ph: "torch.Tensor",
    *,
    homology_dims: Sequence[int] | None,
    n_birth_bins: int,
    n_life_bins: int,
    birth_range: tuple[float, float] | None,
    life_range: tuple[float, float] | None,
    quantile_range: tuple[float, float] | None,
    sigma: float | None,
    weight_power: float,
    drop_nonfinite: bool,
    normalize: bool,
    dtype: Any | None,
    return_metadata: bool,
) -> "torch.Tensor" | tuple["torch.Tensor", dict[str, Any]]:
    import torch

    if ph.ndim != 2 or ph.shape[1] < 3:
        raise ValueError("`ph` must be a 2D tensor with at least 3 columns.")
    if not ph.is_floating_point():
        raise TypeError(f"Expected floating-point PH tensor, got dtype {ph.dtype}.")

    out_dtype = _resolve_torch_float_dtype(dtype, fallback=ph.dtype)
    if ph.dtype not in (torch.float32, torch.float64):
        ph = ph.float()  # In half precision even a lifetime can overflow.
    dims_raw = ph[:, 0]
    births = ph[:, 1]
    deaths = ph[:, 2]
    dim_finite = torch.isfinite(dims_raw)
    dim_in_i64 = (dims_raw >= -9223372036854775808.0) & (dims_raw < 9223372036854775808.0)
    if ph.dtype == torch.float64:  # The core writes infinite values as DBL_MAX and -DBL_MAX.
        finite_mask = dim_finite & (births.abs() < _INF_CUTOFF) & (deaths.abs() < _INF_CUTOFF)
    else:
        finite_mask = dim_finite & torch.isfinite(births) & torch.isfinite(deaths)
    dims = torch.where(dim_in_i64, dims_raw.detach(), 0).to(dtype=torch.int64)

    homology_dims_tuple = _validate_homology_dims(
        homology_dims,
        default_dims=(
            ()
            if homology_dims is not None
            else _default_dims_from_torch(dims_raw[finite_mask] if drop_nonfinite else dims_raw)
        ),
    )
    dim_values = torch.tensor(homology_dims_tuple, device=ph.device, dtype=torch.int64)
    valid = finite_mask & dim_in_i64 & torch.any(dims[:, None] == dim_values[None, :], dim=1)
    has_valid = bool(torch.any(valid))

    # Without an interval in these dimensions the image is zero; its ranges are those of the others.
    ranged_births: torch.Tensor | None = None
    ranged_lifetimes: torch.Tensor | None = None
    if birth_range is None or life_range is None or quantile_range is not None or return_metadata:
        ranged = valid if has_valid else finite_mask
        ranged_births = births[ranged].detach()
        ranged_lifetimes = deaths[ranged].detach() - ranged_births
        (b_min, b_max), (l_min, l_max), sigma = _image_settings(
            ranged_births,
            ranged_lifetimes,
            birth_range=birth_range,
            life_range=life_range,
            quantile_range=quantile_range,
            sigma=sigma,
        )
    else:
        empty = births[:0].detach()
        (b_min, b_max), (l_min, l_max), sigma = _image_settings(
            empty,
            empty,
            birth_range=birth_range,
            life_range=life_range,
            quantile_range=quantile_range,
            sigma=sigma,
        )

    # Half precision is too coarse for the sums: compute in float32 and round once.
    work_dtype = out_dtype if out_dtype in (torch.float32, torch.float64) else torch.float32
    birth_centers = torch.linspace(
        b_min, b_max, n_birth_bins, device=ph.device, dtype=work_dtype
    )
    life_centers = torch.linspace(
        l_min, l_max, n_life_bins, device=ph.device, dtype=work_dtype
    )

    chunk = max(1, int(_PI_CHUNK))
    pi_fn = None
    wp = float(weight_power)
    channels = []
    for dim in homology_dims_tuple:
        mask = valid & (dims == dim)
        b_sel = births[mask]
        n_c = b_sel.shape[0]
        if n_c == 0:
            total = (
                torch.zeros((n_life_bins, n_birth_bins), device=ph.device, dtype=work_dtype)
                + b_sel.to(dtype=work_dtype).sum()
            )
        elif n_c <= chunk:
            births_c = b_sel.to(dtype=work_dtype)
            lifes_c = (deaths[mask] - b_sel).to(dtype=work_dtype)
            weights_c = _lifetime_weights(lifes_c, wp)
            rows = weights_c[:, None] * _gaussians(lifes_c, life_centers, sigma)
            with _without_autocast(ph.device.type):
                total = (
                    torch.zeros((n_life_bins, n_birth_bins), device=ph.device, dtype=work_dtype)
                    + rows.T @ _gaussians(births_c, birth_centers, sigma)
                )
        else:
            if pi_fn is None:
                pi_fn = _get_pi_torch_fn()
            births_c = b_sel.to(dtype=work_dtype)
            lifes_c = (deaths[mask] - b_sel).to(dtype=work_dtype)
            weights_c = _lifetime_weights(lifes_c, wp)
            total = pi_fn.apply(
                births_c, lifes_c, weights_c, birth_centers, life_centers, sigma, chunk
            )
        channels.append(total)
    image = torch.stack(channels)

    if normalize:
        sums = image.sum(dim=(1, 2), keepdim=True)
        image = image / torch.where(sums > 0, sums, 1.0)
    image = image.to(dtype=out_dtype)

    if not return_metadata:
        return image

    assert ranged_births is not None and ranged_lifetimes is not None
    metadata = {
        "homology_dims": homology_dims_tuple,
        "n_birth_bins": int(n_birth_bins),
        "n_life_bins": int(n_life_bins),
        "birth_range": (b_min, b_max),
        "life_range": (l_min, l_max),
        "birth_centers": birth_centers.to(dtype=out_dtype),
        "life_centers": life_centers.to(dtype=out_dtype),
        "sigma": float(sigma),
        "weight_power": float(weight_power),
        "drop_nonfinite": bool(drop_nonfinite),
        "normalize": bool(normalize),
        "n_input_pairs": int(ph.shape[0]),
        "n_finite_pairs": int(finite_mask.sum().item()),
        "n_counted_pairs": int(valid.sum().item()),
        "lifetime_outside": _lifetime_outside(
            ranged_births, ranged_lifetimes, (b_min, b_max), (l_min, l_max)
        ) if has_valid else 0.0,
    }
    return image, metadata


def fit_persistence_image(
    diagrams: np.ndarray | "torch.Tensor" | Iterable[np.ndarray | "torch.Tensor"],
    *,
    homology_dims: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Choose persistence-image settings that suit every diagram of a dataset.

    Images are comparable only when they share these settings. Fit them once, on
    the training samples, and pass them on for every sample:

    >>> settings = cripser.fit_persistence_image(train, homology_dims=(0, 1))
    >>> images = [cripser.persistence_image(ph, **settings) for ph in diagrams]

    Parameters
    - diagrams:
      PH tables with columns `[dim, birth, death, ...]`, as NumPy arrays or torch
      tensors: any iterable, such as a list or a generator, or a single table.
    - homology_dims:
      Dimensions to include. Defaults to those with a finite interval in some diagram.

    Returns
    - settings:
      A dict of plain numbers: `homology_dims`; `birth_range`, from the smallest to
      the largest birth; `life_range`, from 0 to the longest lifetime; and `sigma`,
      an eighth of the longer range. Infinite intervals are left out. If every birth
      is the same, `birth_range` is centered there and as long as `life_range`.
    """
    if getattr(diagrams, "ndim", None) == 2:
        diagrams = [diagrams]
    selected = None if homology_dims is None else _validate_homology_dims(homology_dims, default_dims=())
    found: set[int] = set()
    seen_small = 0
    births, lifetimes = [], []  # the extremes of each diagram
    for ph in diagrams:
        if _is_tensor(ph):
            if not ph.is_floating_point():
                raise TypeError(f"Expected floating-point PH tensor, got dtype {ph.dtype}.")
            if ph.ndim != 2 or ph.shape[1] < 3:
                raise ValueError("`ph` must be a 2D array with at least 3 columns.")
            n = int(ph.shape[0])
            source_is_sliceable = True
        elif isinstance(ph, np.ndarray):
            if ph.ndim != 2 or ph.shape[1] < 3:
                raise ValueError("`ph` must be a 2D array with at least 3 columns.")
            n = int(ph.shape[0])
            source_is_sliceable = True
        else:
            ph = _numpy_table_3col(ph)
            n = int(ph.shape[0])
            source_is_sliceable = False
        b_min_d = np.inf
        b_max_d = -np.inf
        l_max_d = -np.inf
        any_keep = False
        for start in range(0, n, _TABLE_CHUNK):
            stop = min(n, start + _TABLE_CHUNK)
            blk = _numpy_table_3col(ph[start:stop, :3]) if source_is_sliceable else ph[start:stop]
            d_raw, b_col, d_col = blk[:, 0], blk[:, 1], blk[:, 2]
            finite = (
                (np.abs(b_col) < _INF_CUTOFF)
                & (np.abs(d_col) < _INF_CUTOFF)
            )
            if selected is not None:
                keep = finite & _in_dims_mask(d_raw, selected)
            else:
                keep = (
                    finite
                    & (d_raw >= -9223372036854775808.0)
                    & (d_raw < 9223372036854775808.0)
                )
            if not np.any(keep):
                continue
            any_keep = True
            if selected is None:
                vals = d_raw[keep].astype(np.int64)
                v_lo, v_hi = int(vals.min()), int(vals.max())
                if 0 <= v_lo and v_hi < 64:
                    for d in np.flatnonzero(np.bincount(vals)).tolist():
                        seen_small |= 1 << d
                else:
                    found.update(np.unique(vals).tolist())
            bk = b_col[keep]
            lk = d_col[keep] - bk
            lo_b = float(bk.min())
            hi_b = float(bk.max())
            hi_l = float(lk.max())
            if lo_b < b_min_d:
                b_min_d = lo_b
            if hi_b > b_max_d:
                b_max_d = hi_b
            if hi_l > l_max_d:
                l_max_d = hi_l
        if any_keep:
            births += [b_min_d, b_max_d]
            lifetimes.append(l_max_d)
    if selected is None:
        for d in range(64):
            if (seen_small >> d) & 1:
                found.add(d)
    birth_range, life_range, sigma = _image_settings(np.array(births), np.array(lifetimes))
    return {
        "homology_dims": tuple(sorted(found)) if selected is None else selected,
        "birth_range": birth_range,
        "life_range": life_range,
        "sigma": sigma,
    }


def persistence_image(
    ph: np.ndarray | Sequence[Sequence[float]] | "torch.Tensor",
    *,
    homology_dims: Sequence[int] | None = None,
    n_life_bins: int = 16,
    n_birth_bins: int = 16,
    birth_range: tuple[float, float] | None = None,
    life_range: tuple[float, float] | None = None,
    quantile_range: tuple[float, float] | None = None,
    sigma: float | None = None,
    weight_power: float = 1.0,
    drop_nonfinite: bool = True,
    normalize: bool = False,
    dtype: Any | None = None,
    return_metadata: bool = False,
) -> (
    np.ndarray
    | "torch.Tensor"
    | tuple[np.ndarray, dict[str, Any]]
    | tuple["torch.Tensor", dict[str, Any]]
):
    """Create a differentiable persistence image from PH pairs.

    Parameters
    - ph:
      PH pairs with shape `(n_pairs, >=3)` and columns `[dim, birth, death, ...]`.
      Accepts NumPy-like input, or a torch tensor when PyTorch is installed.
    - homology_dims:
      Dimensions to include. Defaults to finite dimensions observed in `ph`.
    - n_life_bins / n_birth_bins:
      Output resolution in lifetime and birth directions.
    - birth_range / life_range:
      Explicit `(min, max)` ranges, the same for every dimension. If omitted, they hold
      every finite pair of `homology_dims`: births from the smallest to the largest,
      lifetimes from 0 to the longest. They then differ between diagrams; use
      `fit_persistence_image` to choose common ranges for a dataset.
    - quantile_range:
      Two quantiles of the births and of the lifetimes, such as `(0.1, 0.9)`, to
      estimate the omitted ranges from instead. The longest lifetimes then lie outside.
    - sigma:
      Gaussian kernel width, in the units of the filtration values. Defaults to an
      eighth of the longer range.
    - weight_power:
      Weight each pair by `max(lifetime, 0) ** weight_power`.
    - drop_nonfinite:
      Infinite pairs never add to the image. If `False`, their dimensions still count
      among those observed in `ph` when `homology_dims` is omitted.
    - normalize:
      If `True`, each homology-channel image is L1-normalized.
    - dtype:
      Output dtype (`numpy` dtype for NumPy input, floating torch dtype for torch input).
    - return_metadata:
      If `True`, also return image ranges, centers, and counting stats. Its
      `lifetime_outside` is the share of the total lifetime in pairs outside the ranges.
    """
    n_life_bins = int(n_life_bins)
    n_birth_bins = int(n_birth_bins)
    if n_life_bins < 1 or n_birth_bins < 1:
        raise ValueError("`n_life_bins` and `n_birth_bins` must be >= 1.")
    if sigma is not None and sigma <= 0:
        raise ValueError("`sigma` must be > 0.")
    if weight_power < 0:
        raise ValueError("`weight_power` must be >= 0.")

    if _is_tensor(ph):
        return _persistence_image_torch(
            ph,
            homology_dims=homology_dims,
            n_birth_bins=n_birth_bins,
            n_life_bins=n_life_bins,
            birth_range=birth_range,
            life_range=life_range,
            quantile_range=quantile_range,
            sigma=sigma,
            weight_power=weight_power,
            drop_nonfinite=drop_nonfinite,
            normalize=normalize,
            dtype=dtype,
            return_metadata=return_metadata,
        )

    return _persistence_image_numpy(
        ph,
        homology_dims=homology_dims,
        n_birth_bins=n_birth_bins,
        n_life_bins=n_life_bins,
        birth_range=birth_range,
        life_range=life_range,
        quantile_range=quantile_range,
        sigma=sigma,
        weight_power=weight_power,
        drop_nonfinite=drop_nonfinite,
        normalize=normalize,
        dtype=dtype,
        return_metadata=return_metadata,
    )


def _strides(stride: int | Sequence[int], ndim: int) -> tuple[int, ...]:
    strides = (stride,) * ndim if np.ndim(stride) == 0 else tuple(stride)
    strides = tuple(operator.index(v) for v in strides)
    if len(strides) != ndim or any(v < 1 for v in strides):
        raise ValueError("`stride` must be a positive integer, or one for each spatial axis.")
    return strides


def create_PH_histogram_volume(
    ph: np.ndarray | Sequence[Sequence[float]] | "torch.Tensor",
    *,
    image_shape: Sequence[int] | None = None,
    reference_volume: np.ndarray | Sequence[float] | None = None,
    homology_dims: Sequence[int] | None = None,
    n_life_bins: int = 4,
    n_birth_bins: int = 4,
    birth_range: tuple[float, float] | None = None,
    life_range: tuple[float, float] | None = None,
    quantile_range: tuple[float, float] = (0.1, 0.9),
    location: LocationMode | Sequence[LocationMode] = "birth",
    stride: int | Sequence[int] = 1,
    weight_power: float = 0.0,
    drop_nonfinite: bool = True,
    dtype: Any = np.float32,
    return_metadata: bool = False,
) -> (
    np.ndarray
    | "torch.Tensor"
    | tuple[np.ndarray, dict[str, Any]]
    | tuple["torch.Tensor", dict[str, Any]]
):
    """Create a channels-first PH histogram volume from CubicalRipser output.

    Parameters
    - ph:
      Array or torch tensor of shape `(n_pairs, >=3)` following CubicalRipser format:
      `[dim, birth, death, x1, y1, z1, ..., x2, y2, z2, ...]`.
    - image_shape / reference_volume:
      Spatial shape of the image. Provide one of them.
    - homology_dims:
      Homology dimensions to include. Default: `range(len(image_shape))`.
    - n_life_bins / n_birth_bins:
      Histogram bins for lifetime `(death-birth)` and birth value.
    - birth_range / life_range:
      Explicit `(min, max)` ranges. If omitted, estimated from the finite pairs of
      `homology_dims` using `quantile_range`. Pairs outside go to the first or last bin.
    - location:
      `"birth"` uses creator coordinates, `"death"` uses destroyer coordinates. Give one
      for each entry of `homology_dims` to combine them: `("birth", "death")` places the
      components and the holes of an image inside themselves.
    - stride:
      Edge length of the blocks of voxels to count in, one for all axes or one for each.
    - weight_power:
      Let each pair add `max(lifetime, 0) ** weight_power`. The default 0 counts pairs.
      With a positive power, the volume of a tensor is differentiable with respect to
      the lifetimes.
    - drop_nonfinite:
      If `True`, remove rows with non-finite birth/death before counting. Those rows have
      no finite lifetime, so they cannot be kept with a positive `weight_power`.
    - dtype:
      Output dtype.
    - return_metadata:
      If `True`, also return bin edges, ranges, and counting stats.

    Returns
    - volume:
      Array of shape `(channels, *grid_shape)`, a tensor on the same device for a tensor,
      where `channels = len(homology_dims) * n_life_bins * n_birth_bins`. Each axis of
      `grid_shape` has `ceil(length / stride)` entries.
    """
    ph_arr = _numpy_table(ph)
    if ph_arr.ndim != 2 or ph_arr.shape[1] < 3:
        raise ValueError("`ph` must be a 2D array with at least 3 columns.")
    n_life_bins = int(n_life_bins)
    n_birth_bins = int(n_birth_bins)
    if n_life_bins < 1 or n_birth_bins < 1:
        raise ValueError("`n_life_bins` and `n_birth_bins` must be >= 1.")
    if weight_power < 0:
        raise ValueError("`weight_power` must be >= 0.")
    if weight_power > 0 and not drop_nonfinite:
        raise ValueError("Pairs without a finite lifetime cannot be weighted by it.")

    spatial_shape = _infer_image_shape(image_shape, reference_volume)
    spatial_ndim = len(spatial_shape)
    strides = _strides(stride, spatial_ndim)
    grid_shape = tuple(-(-n // step) for n, step in zip(spatial_shape, strides))

    total_coord_cols = ph_arr.shape[1] - 3
    if total_coord_cols < 2:
        raise ValueError(
            "CubicalRipser output with coordinates is required (expected >= 5 columns)."
        )
    spatial_from_ph = total_coord_cols // 2
    if spatial_from_ph < spatial_ndim:
        raise ValueError(
            f"`ph` appears to contain {spatial_from_ph}D coordinates, "
            f"but requested image_shape has {spatial_ndim} dims."
        )

    homology_dims_tuple = _validate_homology_dims(
        homology_dims,
        default_dims=tuple(range(spatial_ndim)),
    )
    locations = (location,) * len(homology_dims_tuple) if isinstance(location, str) else tuple(location)
    if len(locations) != len(homology_dims_tuple) or not {"birth", "death"}.issuperset(locations):
        raise ValueError("`location` must be 'birth' or 'death', or one of them for each homology dimension.")
    dims_raw, births, deaths = ph_arr[:, 0], ph_arr[:, 1], ph_arr[:, 2]
    dim_finite = np.isfinite(dims_raw)
    finite_mask = (
        dim_finite
        & (np.abs(births) < _INF_CUTOFF)
        & (np.abs(deaths) < _INF_CUTOFF)
    )
    in_dim = _in_dims_mask(dims_raw, homology_dims_tuple)

    # Without a finite pair in these dimensions, the ranges are those of the others.
    ranged = in_dim if np.any(finite_mask & in_dim) else dim_finite
    with_birth = finite_mask if drop_nonfinite else (np.abs(births) < _INF_CUTOFF)
    if birth_range is not None and life_range is not None:
        if np.any(with_birth & ranged) and np.any(finite_mask & ranged):
            q_low, q_high = quantile_range
            if not (0.0 <= q_low < q_high <= 1.0):
                raise ValueError("`quantile_range` must satisfy 0 <= low < high <= 1.")
        (b_min, b_max), (l_min, l_max) = _validate_resolved_ranges(
            float(birth_range[0]),
            float(birth_range[1]),
            float(life_range[0]),
            float(life_range[1]),
            name="Histogram",
        )
    else:
        fi_ranged = finite_mask & ranged
        (b_min, b_max), (l_min, l_max) = _resolve_ranges(
            births[with_birth & ranged],
            deaths[fi_ranged] - births[fi_ranged],
            birth_range=birth_range,
            life_range=life_range,
            quantile_range=quantile_range,
        )
    birth_edges = _interior_edges((b_min, b_max), n_birth_bins)
    life_edges = _interior_edges((l_min, l_max), n_life_bins)

    rows = np.flatnonzero((finite_mask & in_dim) if drop_nonfinite else in_dim)
    slots = np.empty(rows.shape, dtype=np.int64)
    uniform_location = len(set(locations)) == 1
    first_coord_const = 3 if locations[0] == "birth" else 3 + spatial_from_ph
    death_dims = [dim for dim, end in zip(homology_dims_tuple, locations) if end == "death"]
    coord_offsets = np.arange(spatial_ndim)
    shape_arr = np.asarray(spatial_shape, dtype=np.int64)
    write_pos = 0
    for start in range(0, rows.size, _TABLE_CHUNK):
        stop = min(rows.size, start + _TABLE_CHUNK)
        r_blk = rows[start:stop]
        dr_blk = dims_raw[r_blk]
        if uniform_location:
            coords_blk = ph_arr[r_blk, first_coord_const:first_coord_const + spatial_ndim].astype(np.int64)
        else:
            at_death = _in_dims_mask(dr_blk, death_dims) if death_dims else np.zeros(r_blk.shape, dtype=bool)
            first_coords = np.where(at_death, 3 + spatial_from_ph, 3)
            coords_blk = ph_arr[r_blk[:, None], first_coords[:, None] + coord_offsets].astype(np.int64)
        in_bounds = np.all((coords_blk >= 0) & (coords_blk < shape_arr), axis=1)
        if not in_bounds.all():
            r_blk = r_blk[in_bounds]
            if r_blk.size == 0:
                continue
            dr_blk = dr_blk[in_bounds]
            coords_blk = coords_blk[in_bounds]
        s_blk = np.zeros(r_blk.shape, dtype=np.int64)
        if len(homology_dims_tuple) > 1:
            for index, dim in enumerate(homology_dims_tuple):
                if index != 0:
                    s_blk[_dim_mask(dr_blk, dim)] = index
        b_blk = births[r_blk]
        with np.errstate(over="ignore", invalid="ignore"):
            l_blk = deaths[r_blk] - b_blk
        s_blk *= n_life_bins
        s_blk += np.searchsorted(life_edges, l_blk, side="left")
        s_blk *= n_birth_bins
        s_blk += np.searchsorted(birth_edges, b_blk, side="left")
        for axis, step in enumerate(strides):
            s_blk *= grid_shape[axis]
            s_blk += coords_blk[:, axis] // step
        end_pos = write_pos + r_blk.size
        if write_pos != start or r_blk.size != (stop - start):
            rows[write_pos:end_pos] = r_blk
        slots[write_pos:end_pos] = s_blk
        write_pos = end_pos
    if write_pos < rows.size:
        rows = rows[:write_pos]
        slots = slots[:write_pos]

    channels = len(homology_dims_tuple) * n_life_bins * n_birth_bins
    shape = (channels, *grid_shape)
    total_slots = math.prod(shape)
    use_dense = (
        slots.size >= 4096
        and total_slots <= _HISTOGRAM_DENSE_MAX_SLOTS
        and total_slots <= 8 * slots.size
    )
    is_torch = _is_tensor(ph)
    if is_torch:
        import torch

        out_dtype = dtype if isinstance(dtype, torch.dtype) else torch.from_numpy(
            np.empty(0, dtype=dtype)).dtype

    if use_dense:
        if weight_power == 0:
            counts = np.bincount(slots, minlength=total_slots).reshape(shape)
            if is_torch:
                volume = torch.from_numpy(counts).to(dtype=out_dtype).to(device=ph.device)
            else:
                volume = counts.astype(dtype, copy=False)
        elif is_torch:
            at = torch.from_numpy(rows).to(device=ph.device)
            lifes = _work_precision(ph[at, 2]) - _work_precision(ph[at, 1])
            weights = _lifetime_weights(lifes, float(weight_power))
            volume = _sums_at(slots, weights, total_slots).reshape(shape).to(dtype=out_dtype)
        else:
            weights = np.maximum(deaths[rows] - births[rows], 0.0) ** weight_power
            sums = np.bincount(slots, weights=weights, minlength=total_slots)
            volume = sums.reshape(shape).astype(dtype, copy=False)
    else:
        # Few slots are filled as a rule, and the volume can be huge: write only those.
        if is_torch:
            volume = torch.zeros(shape, dtype=out_dtype, device=ph.device)
        else:
            volume = np.zeros(shape, dtype=dtype)
        if weight_power == 0:
            filled, sums = np.unique(slots, return_counts=True)
        else:
            filled, position = np.unique(slots, return_inverse=True)
            if is_torch:
                at = torch.from_numpy(rows).to(device=ph.device)
                lifes = _work_precision(ph[at, 2]) - _work_precision(ph[at, 1])
                weights = _lifetime_weights(lifes, float(weight_power))
            else:
                weights = np.maximum(deaths[rows] - births[rows], 0.0) ** weight_power
            sums = _sums_at(position.reshape(-1), weights, len(filled))
        if is_torch:
            filled = torch.from_numpy(filled).to(device=ph.device)
            volume.view(-1)[filled] = torch.as_tensor(sums).to(device=ph.device, dtype=out_dtype)
        else:
            volume.reshape(-1)[filled] = sums

    if not return_metadata:
        return volume

    metadata = {
        "image_shape": spatial_shape,
        "homology_dims": homology_dims_tuple,
        "n_birth_bins": int(n_birth_bins),
        "n_life_bins": int(n_life_bins),
        "birth_range": (b_min, b_max),
        "life_range": (l_min, l_max),
        "birth_edges": birth_edges,
        "life_edges": life_edges,
        "location": location if isinstance(location, str) else locations,
        "stride": strides,
        "weight_power": float(weight_power),
        "n_input_pairs": int(ph_arr.shape[0]),
        "n_finite_pairs": int(finite_mask.sum()) if drop_nonfinite else int(ph_arr.shape[0]),
        "n_counted_pairs": int(rows.shape[0]),
    }
    return volume, metadata

__all__ = ["create_PH_histogram_volume", "fit_persistence_image", "persistence_image"]
