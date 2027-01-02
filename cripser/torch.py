# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""Differentiable cubical persistence, and losses for images and segmentation probabilities."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from numbers import Integral
from typing import Callable, Iterable, Iterator, Sequence

import numpy as np
import torch

from ._cripser import bettiNumbers as _betti_numbers_native  # type: ignore
from .torch_utils import _check_mps_shape, _to_device, compute_ph_torch, finite_lifetimes
from .utils import _INF_CUTOFF
from .curves import (
    betti_curve,
    euler_curve,
    fit_curves,
    persistence_landscape,
    persistence_statistics,
)
from .vectorization import create_PH_histogram_volume, fit_persistence_image, persistence_image

compute_ph = compute_ph_torch
__all__ = [
    "compute_ph", "compute_ph_batch", "compute_ph_torch", "finite_lifetimes",
    "fit_persistence_image", "persistence_image", "create_PH_histogram_volume",
    "fit_curves", "betti_curve", "persistence_landscape", "euler_curve",
    "persistence_statistics", "betti_numbers", "TopologicalLoss", "LandscapeLoss",
    "WassersteinLoss", "TotalPersistenceLoss",
]


def _check_threads(n_threads: int | None) -> int | None:
    if n_threads is None:
        return None
    if isinstance(n_threads, bool) or not isinstance(n_threads, Integral) or n_threads < 0:
        raise ValueError("n_threads must be a nonnegative integer or None")
    return int(n_threads)


def _map_threads(n_threads: int | None, executor: ThreadPoolExecutor | None) -> int:
    if executor is not None and not isinstance(executor, ThreadPoolExecutor):
        raise TypeError("executor must be a ThreadPoolExecutor or None")
    if n_threads is None:
        return 0 if executor is None else 1
    return n_threads


def _parallel_map(
    executor: ThreadPoolExecutor,
    function: Callable[..., torch.Tensor],
    maps: Iterable,
    n_threads: int,
) -> Iterator[torch.Tensor]:
    # Grad and inference modes are thread-local. executor.map keeps input
    # order even when individual maps complete in a different order.
    grad = torch.is_grad_enabled()
    inference = torch.is_inference_mode_enabled()

    def run(p):
        with torch.inference_mode(inference), torch.set_grad_enabled(grad):
            return function(p, n_threads)

    return executor.map(run, maps)


def compute_ph_batch(
    arr: torch.Tensor,
    *,
    spatial_dims: int = 2,
    filtration: str = "V",
    maxdim: int = 3,
    top_dim: bool = False,
    embedded: bool = False,
    location: str = "yes",
    periodic: bool | Sequence[bool] = False,
    n_threads: int | None = None,
    threshold: float | None = None,
    critical: bool = True,
    coeff: int = 2,
    executor: ThreadPoolExecutor | None = None,
) -> list[torch.Tensor]:
    """Compute differentiable PH tables for independent maps in a batch.

    Pass a floating-point tensor of shape (N, *spatial) with exactly
    ``spatial_dims`` spatial axes (1 to 4). The result is a list of N tables
    on the input device, in input order. Each may have a different row count.
    An empty batch returns an empty list.

    PH options apply to each map as in ``compute_ph``. Without an executor,
    maps run sequentially with native auto scheduling. A caller-provided
    ThreadPoolExecutor processes CPU maps concurrently with ``n_threads=1``
    per map by default. Even then, the two planar sweeps can run concurrently.
    Set ``n_threads`` to override either default.
    """
    if not isinstance(arr, torch.Tensor) or not arr.is_floating_point():
        raise TypeError("arr must be a floating point tensor")
    if (isinstance(spatial_dims, bool) or not isinstance(spatial_dims, Integral)
            or not 1 <= spatial_dims <= 4):
        raise ValueError("spatial_dims must be an integer from 1 to 4")
    if arr.ndim != spatial_dims + 1:
        raise ValueError("expected one batch axis followed by spatial_dims spatial axes")
    if 0 in arr.shape[1:]:
        raise ValueError("spatial axes must be nonempty")
    threads = _map_threads(_check_threads(n_threads), executor)
    if arr.shape[0] == 0:
        return []

    def diagram(p, workers):
        return compute_ph(
            p, filtration=filtration, maxdim=maxdim, top_dim=top_dim,
            embedded=embedded, location=location, periodic=periodic,
            n_threads=workers, threshold=threshold, critical=critical, coeff=coeff,
        )

    if executor is None:
        return [diagram(p, threads) for p in arr.unbind()]
    # Keep device transfers on the caller's stream. Autograd follows both
    # copies and the unbind back to the corresponding maps in the input.
    if arr.device.type == "mps":
        _check_mps_shape(arr.shape[1:])
    tables = _parallel_map(executor, diagram, arr.cpu().unbind(), threads)
    if arr.device.type == "cpu":
        return list(tables)
    return [_to_device(ph, arr.device) for ph in tables]


def _unbind(x: torch.Tensor, axes: int) -> Iterable[torch.Tensor]:
    # Unbind assembles the gradient once per axis. Repeated indexing
    # creates a full-sized gradient buffer for each selected map.
    if axes == 1:
        return x.unbind()
    return (channel for sample in x.unbind() for channel in sample.unbind())


def _check_axes(x: torch.Tensor, spatial_dims: int) -> None:
    if not spatial_dims <= x.ndim <= spatial_dims + 2:
        raise ValueError("expected spatial_dims axes plus optional batch and channel axes")
    if 0 in x.shape[-spatial_dims:]:
        raise ValueError("spatial axes must be nonempty")


def _check_same_shape(target: torch.Tensor, x: torch.Tensor) -> None:
    if target.shape != x.shape:
        raise ValueError(f"the target has shape {tuple(target.shape)}, not the same shape as "
                         f"the input, {tuple(x.shape)}")


def betti_numbers(
    masks: torch.Tensor,
    *,
    filtration: str = "T",
    spatial_dims: int = 2,
    n_threads: int | None = None,
    executor: ThreadPoolExecutor | None = None,
) -> torch.Tensor:
    """Count the components, loops and, in 3D, voids of binary masks.

    ``masks`` holds False and True, or 0 and 1, with ``spatial_dims`` trailing
    spatial axes and up to two leading ones. The result is an integer tensor of
    shape ``(*leading, spatial_dims)`` on the same device, starting at H0. With
    T (default) pixels that touch diagonally are connected, with V they are not.

    Its difference between a predicted and a true mask is the Betti error of a
    segmentation. See ``TopologicalLoss`` for ``n_threads`` and ``executor``.
    """
    spatial_dims = _check_spatial_dims(spatial_dims)
    filtration = _check_filtration(filtration)
    if not isinstance(masks, torch.Tensor):
        raise TypeError("masks must be a tensor")
    _check_axes(masks, spatial_dims)
    counts = _betti_numbers(
        masks, filtration=filtration, maxdim=spatial_dims - 1,
        spatial_dims=spatial_dims, n_threads=_check_threads(n_threads),
        executor=executor,
    )
    return counts.to(device=masks.device)


def _betti_numbers(
    masks: torch.Tensor,
    *,
    filtration: str,
    maxdim: int,
    spatial_dims: int,
    n_threads: int | None,
    executor: ThreadPoolExecutor | None,
) -> torch.Tensor:
    """The Betti numbers up to ``maxdim`` of every mask, on the CPU."""
    threads = _map_threads(n_threads, executor)
    m = masks.detach()
    if m.dtype == torch.bool:
        present = m
    else:
        present = m != 0
        if not (present == m).all():
            raise ValueError("masks must hold 0 and 1 only")
    degrees = maxdim + 1
    leading = masks.shape[:-spatial_dims]
    if present.numel() == 0:
        return torch.empty((*leading, degrees), dtype=torch.int64)
    tcon = filtration == "T"
    if executor is None:
        if present.device.type == "cpu" or not leading:
            return torch.from_numpy(
                _betti_numbers_native(
                    present.cpu().view(torch.uint8),
                    spatial_dims=spatial_dims, tconstruction=tcon,
                    maxdim=maxdim, n_threads=threads,
                )
            )
        # Bound host staging memory to one map at a time for non-CPU batches.
        counts = [
            torch.from_numpy(
                _betti_numbers_native(
                    mask.cpu().view(torch.uint8),
                    spatial_dims=spatial_dims, tconstruction=tcon,
                    maxdim=maxdim, n_threads=threads,
                )
            )
            for mask in _unbind(present, len(leading))
        ]
        return torch.stack(counts).to(torch.int64).reshape(*leading, degrees)

    present_cpu = present.cpu()
    maps = (present_cpu,) if not leading else _unbind(present_cpu, len(leading))

    def count(mask, workers):
        return torch.from_numpy(
            _betti_numbers_native(
                mask.view(torch.uint8),
                spatial_dims=spatial_dims, tconstruction=tcon,
                maxdim=maxdim, n_threads=workers,
            )
        )

    counts = list(_parallel_map(executor, count, maps, threads))
    return torch.stack(counts).to(torch.int64).reshape(*leading, degrees)


def _check_filtration(filtration: str) -> str:
    if not isinstance(filtration, str) or filtration.upper() not in {"V", "T"}:
        raise ValueError("filtration must be 'V' or 'T'")
    return filtration.upper()


def _check_spatial_dims(spatial_dims: int) -> int:
    if not isinstance(spatial_dims, Integral) or spatial_dims not in (2, 3):
        raise ValueError("spatial_dims must be 2 for images or 3 for volumes")
    return int(spatial_dims)


class _MapLoss(torch.nn.Module):
    """A loss of each image or volume in a batch, reduced over the leading axes."""

    def __init__(self, filtration: str, spatial_dims: int, reduction: str,
                 n_threads: int | None) -> None:
        super().__init__()
        self.spatial_dims = _check_spatial_dims(spatial_dims)
        self.filtration = _check_filtration(filtration)
        if reduction not in ("mean", "sum", "none"):
            raise ValueError("reduction must be 'mean', 'sum' or 'none'")
        self.reduction = reduction
        self.n_threads = _check_threads(n_threads)

    def extra_repr(self) -> str:
        return ", ".join(f"{name}={value!r}" for name, value in vars(self).items()
                         if name != "training" and not name.startswith("_"))

    def _map_loss(self, maps: tuple[torch.Tensor, ...], n_threads: int) -> torch.Tensor:
        """The loss of one map, on the CPU. ``maps`` has its part of each input."""
        raise NotImplementedError

    def _check_input(self, x: torch.Tensor, name: str) -> None:
        if not isinstance(x, torch.Tensor) or not x.is_floating_point():
            raise TypeError(f"{name} must be a floating point tensor")
        _check_axes(x, self.spatial_dims)

    def _reduce(self, inputs: tuple[torch.Tensor, ...],
                executor: ThreadPoolExecutor | None) -> torch.Tensor:
        # Every input has the leading axes of the first one.
        threads = _map_threads(self.n_threads, executor)
        x = inputs[0]
        dtype = torch.promote_types(x.dtype, torch.float32)
        if x.numel() == 0:
            # A zero that is connected to every input with a gradient.
            result = x.new_zeros(x.shape[:-self.spatial_dims], dtype=dtype)
            for t in inputs:
                if t.is_floating_point():
                    axes = tuple(range(-self.spatial_dims, 0))
                    result = result + t.sum(dim=axes, dtype=dtype).to(x.device)
            return result if self.reduction == "none" else result.sum()
        leading = x.shape[:-self.spatial_dims]
        # Stage a parallel batch on the caller's device stream. In serial
        # mode transfer one map at a time to bound host memory for volumes.
        if executor is not None:
            inputs = tuple(t.cpu() for t in inputs)
        if not leading:
            result = self._map_loss(tuple(t.cpu() for t in inputs), threads)
        else:
            maps = zip(*(_unbind(t, len(leading)) for t in inputs))
            if executor is None:
                losses = [self._map_loss(tuple(t.cpu() for t in m), threads) for m in maps]
            else:
                losses = list(_parallel_map(executor, self._map_loss, maps, threads))
            result = torch.stack(losses)
            if self.reduction == "mean":
                result = result.mean()
            elif self.reduction == "sum":
                result = result.sum()
            else:
                result = result.reshape(leading)
        if x.device.type == "mps":
            return _to_device(result, x.device)
        return result.to(device=x.device, dtype=dtype)


def _longest(lengths: torch.Tensor, rows: torch.Tensor, count: int) -> torch.Tensor:
    k = min(count, rows.numel())
    return rows[lengths.detach()[rows].topk(k, sorted=False).indices]


def _check_counts(counts: Sequence[int], spatial_dims: int, name: str) -> tuple[int, ...]:
    counts = tuple(counts)
    if not 1 <= len(counts) <= spatial_dims:
        raise ValueError(f"{name} must have between 1 and spatial_dims entries")
    if any(isinstance(k, bool) or not isinstance(k, Integral) or k < 0 for k in counts):
        raise ValueError(f"{name} must contain nonnegative integers")
    return tuple(map(int, counts))


class TopologicalLoss(_MapLoss):
    """Penalize deviations from target Betti numbers in foreground probabilities.

    Parameters
    ----------
    target_betti : sequence of int
        Target feature counts starting at H0, the same for every map. Omitted
        higher degrees are ignored. The call can give targets for each map instead.
    filtration : {"T", "V"}
        Use top-dimensional cells (T) or vertices (V) for probability values.
    spatial_dims : {2, 3}
        Number of trailing spatial axes. Set to 3 for volumes. Up to two
        leading axes (batch, channel) index independent maps.
    reduction : {"mean", "sum", "none"}
        Average over maps, sum them, or keep the leading axes.
    n_threads : int or None
        Native PH workers per map. None selects the native default (0)
        for sequential maps and 1 with a caller-provided thread pool.
        The two 2D sweeps can still run concurrently with one worker.
    degree_weights : sequence of float or None
        Factors for the terms of H0, H1 and, in 3D, H2. None weights them alike.
        A degree with weight 0, or without a weight, is ignored.

    Notes
    -----
    The filtration takes high probabilities first. In each degree, the longest
    target number of bars should have length one, the rest zero. The loss sums
    squared errors, treating missing bars as length zero. The essential H0 bar
    ends at probability zero and counts toward the target.
    """

    def __init__(
        self,
        target_betti: Sequence[int] = (1, 0),
        filtration: str = "T",
        *,
        spatial_dims: int = 2,
        reduction: str = "mean",
        n_threads: int | None = None,
        degree_weights: Sequence[float] | None = None,
    ) -> None:
        super().__init__(filtration, spatial_dims, reduction, n_threads)
        self.target_betti = _check_counts(target_betti, self.spatial_dims, "target_betti")
        if degree_weights is None:
            degree_weights = (1.0,) * self.spatial_dims
        weights = tuple(float(w) for w in degree_weights)
        if (not 1 <= len(weights) <= self.spatial_dims
                or not all(0 <= w < float("inf") for w in weights)):
            raise ValueError("degree_weights must have a nonnegative number for each degree")
        self.degree_weights = weights

    def _map_loss(self, maps: tuple[torch.Tensor, ...], n_threads: int) -> torch.Tensor:
        # PH runs on the CPU. Keep the diagram there and transfer only the loss back.
        p, counts = maps
        weights = self._used_weights()[:len(counts)]
        ph = compute_ph(-p, filtration=self.filtration,
                        maxdim=len(weights) - 1, n_threads=n_threads)
        death = ph[:, 2]
        lengths = torch.where(torch.isinf(death), 0.0, death) - ph[:, 1]
        target = torch.zeros_like(lengths)
        factor = torch.ones_like(lengths)
        missing = 0.0
        for dim, (count, weight) in enumerate(zip(counts.tolist(), weights)):
            rows = torch.where(ph[:, 0] == dim)[0]
            factor[rows] = weight
            longest = _longest(lengths, rows, count)
            target[longest] = 1
            missing += weight * (count - longest.numel())
        return (factor * (lengths - target).square()).sum() + missing

    def _used_weights(self) -> tuple[float, ...]:
        """The weights up to the highest degree that counts, or that of H0."""
        used = [dim for dim, weight in enumerate(self.degree_weights) if weight > 0]
        return self.degree_weights[:max(used, default=0) + 1]

    def _counts(self, probabilities, target, target_betti, executor) -> torch.Tensor:
        """The target Betti numbers of every map, on the CPU."""
        leading = probabilities.shape[:-self.spatial_dims]
        if target is not None:
            if target_betti is not None:
                raise ValueError("give either target or target_betti")
            if not isinstance(target, torch.Tensor):
                raise TypeError("target must be a tensor")
            _check_same_shape(target, probabilities)
            return _betti_numbers(
                target, filtration=self.filtration,
                maxdim=len(self._used_weights()) - 1,
                spatial_dims=self.spatial_dims,
                n_threads=self.n_threads, executor=executor,
            )
        if target_betti is None:
            return torch.tensor(self.target_betti).expand(*leading, -1)
        counts = torch.as_tensor(target_betti).cpu()
        if (counts.is_floating_point() or counts.is_complex() or counts.dtype == torch.bool
                or counts.shape[:-1] != leading or counts.ndim == 0
                or not 1 <= counts.shape[-1] <= self.spatial_dims or (counts < 0).any()):
            raise ValueError(
                "target_betti must hold nonnegative integers, with the leading axes of "
                "probabilities and one entry for each degree"
            )
        return counts

    def forward(
        self,
        probabilities: torch.Tensor,
        target: torch.Tensor | None = None,
        *,
        target_betti: torch.Tensor | None = None,
        executor: ThreadPoolExecutor | None = None,
    ) -> torch.Tensor:
        """Score foreground probabilities in [0, 1].

        To give every map its own target, pass either ``target``, binary masks
        of the same shape, whose Betti numbers are counted in every degree, or
        ``target_betti``, an integer tensor of shape ``(*leading, degrees)``.
        Both replace the numbers given to the constructor.

        Pass a reusable ThreadPoolExecutor to compute independent maps
        concurrently. The caller owns the pool. Run backward on the result.
        """
        _map_threads(self.n_threads, executor)  # Check the executor first.
        self._check_input(probabilities, "probabilities")
        if probabilities.numel():
            low, high = torch.aminmax(probabilities.detach())
            if not ((low >= 0) & (high <= 1)):
                raise ValueError("probabilities must be finite and in [0, 1]")
        counts = self._counts(probabilities, target, target_betti, executor)
        return self._reduce((probabilities, counts), executor)


class _TargetLoss(_MapLoss):
    """A loss of the diagrams of two images, for values in a given range."""

    def __init__(self, value_range: tuple[float, float], filtration: str, superlevel: bool,
                 homology_dims: Sequence[int] | None, spatial_dims: int, reduction: str,
                 n_threads: int | None) -> None:
        super().__init__(filtration, spatial_dims, reduction, n_threads)
        low, high = (float(v) for v in value_range)
        if not -_INF_CUTOFF < low < high < _INF_CUTOFF:
            raise ValueError("value_range must be finite and satisfy min < max")
        dims = tuple(range(self.spatial_dims)) if homology_dims is None else tuple(homology_dims)
        if (not dims or len(set(dims)) < len(dims)
                or any(isinstance(d, bool) or not isinstance(d, Integral)
                       or not 0 <= d < self.spatial_dims for d in dims)):
            raise ValueError("homology_dims must be distinct integers below spatial_dims")
        self.value_range = (low, high)
        self.superlevel = bool(superlevel)
        self.homology_dims = tuple(map(int, dims))

    def _intervals(self, x: torch.Tensor, n_threads: int) -> torch.Tensor:
        """The columns dim, birth and death for the values clipped to the range.

        With ``superlevel`` the values and the range are negated.
        """
        low, high = self.value_range
        if self.superlevel:
            x, low, high = -x, -high, -low
        # At the threshold, every interval still alive ends: at the end of the range,
        # which rounding to the type of x can move up. Values there must enter to get
        # a gradient; without one, leaving them out is faster.
        end = max(high, torch.tensor(high, dtype=x.dtype).item())
        differentiable = x.requires_grad and torch.is_grad_enabled()
        threshold = math.nextafter(end, math.inf) if differentiable else end
        # Not clamp: since PyTorch 2.14 it gives values equal to a bound, such as
        # probabilities of exactly 0 or 1, no gradient.
        ph = compute_ph(torch.where(x < low, low, x), filtration=self.filtration,
                        maxdim=max(self.homology_dims), threshold=threshold, n_threads=n_threads)
        deaths = torch.where(ph[:, 2] > end, end, ph[:, 2])
        return torch.stack((ph[:, 0], ph[:, 1], deaths), dim=1)

    def forward(
        self,
        input: torch.Tensor,
        target: torch.Tensor,
        *,
        executor: ThreadPoolExecutor | None = None,
    ) -> torch.Tensor:
        """Compare ``input`` with ``target``, of the same shape. The target can be a mask.

        ``executor`` is as in ``TopologicalLoss``.
        """
        self._check_input(input, "input")
        if not isinstance(target, torch.Tensor):
            raise TypeError("target must be a tensor")
        _check_same_shape(target, input)
        if not target.is_floating_point():
            target = target.to(input.dtype)
        return self._reduce((input, target), executor)


class LandscapeLoss(_TargetLoss):
    """Compare the persistence landscapes of images with those of target images.

    Unlike ``TopologicalLoss``, it takes any real values and a target that need
    not be binary, and it compares at which values the features appear and
    vanish. It does not compare where they are.

    Parameters
    ----------
    value_range : (float, float)
        The range of values to compare. Values outside it are clipped to it
        and get no gradient.
    filtration : {"V", "T"}
        Use vertices (V) or top-dimensional cells (T) for the values.
    superlevel : bool
        Take high values first, as for a bright foreground.
    homology_dims : sequence of int or None
        Dimensions to compare. None takes all from H0 to ``spatial_dims - 1``.
    n_layers, n_bins : int
        Resolution of the landscapes, as in ``persistence_landscape``.
    spatial_dims, reduction, n_threads
        As in ``TopologicalLoss``.

    Notes
    -----
    The loss of a map is the squared L2 distance of the landscapes, summed over
    dimensions and layers, in units in which an interval as long as the range
    adds about one if only one of the two images has it. Infinite intervals end
    at the end of the range.
    """

    def __init__(
        self,
        value_range: tuple[float, float] = (0.0, 1.0),
        filtration: str = "V",
        *,
        superlevel: bool = False,
        homology_dims: Sequence[int] | None = None,
        n_layers: int = 10,
        n_bins: int = 32,
        spatial_dims: int = 2,
        reduction: str = "mean",
        n_threads: int | None = None,
    ) -> None:
        super().__init__(value_range, filtration, superlevel, homology_dims, spatial_dims,
                         reduction, n_threads)
        if any(isinstance(n, bool) or not isinstance(n, Integral) or n < 1
               for n in (n_layers, n_bins)):
            raise ValueError("n_layers and n_bins must be positive integers")
        self.n_layers = int(n_layers)
        self.n_bins = int(n_bins)

    def _landscape(self, x: torch.Tensor, n_threads: int) -> torch.Tensor:
        low, high = self.value_range
        return persistence_landscape(
            self._intervals(x, n_threads), homology_dims=self.homology_dims,
            value_range=(-high, -low) if self.superlevel else (low, high),
            n_layers=self.n_layers, n_bins=self.n_bins,
        ) / (high - low)

    def _map_loss(self, maps: tuple[torch.Tensor, ...], n_threads: int) -> torch.Tensor:
        x, target = (self._landscape(m, n_threads) for m in maps)
        # The squared tent of an interval of length 1 has the integral 1/12.
        return 12.0 * (x - target).square().sum() / self.n_bins


class WassersteinLoss(_TargetLoss):
    """Compare the diagrams of images with those of target images by optimal matching.

    Try the faster losses first: ``TopologicalLoss`` for masks, ``LandscapeLoss`` for
    other targets. The losses measure different aspects of the diagrams. This loss
    matches every interval with one of the target or with the diagonal. Its memory
    grows with the product of the numbers of intervals, and its time at least so:
    two noisy images of 256 x 256 pixels take seconds to minutes.

    Requires the optional packages POT and SciPy.

    Parameters
    ----------
    value_range, filtration, superlevel, homology_dims
        As in ``LandscapeLoss``.
    p : float
        Order of the distance; at least 1. The loss sums the ``p``-th powers of the
        lengths of the matches.
    q : float
        Norm for the length of a match in the plane of births and deaths; at least 1,
        and ``math.inf`` for the largest coordinate.
    spatial_dims, reduction, n_threads
        As in ``TopologicalLoss``.

    Notes
    -----
    The loss of a map is the sum over the dimensions of ``W_p ** p``, with values in
    units of the range. An interval as long as the range adds ``2 ** (p / q - p)`` if
    only one of the two images has it: 0.5 with the defaults. Infinite intervals end
    at the end of the range.
    """

    def __init__(
        self,
        value_range: tuple[float, float] = (0.0, 1.0),
        filtration: str = "V",
        *,
        superlevel: bool = False,
        homology_dims: Sequence[int] | None = None,
        p: float = 2.0,
        q: float = 2.0,
        spatial_dims: int = 2,
        reduction: str = "mean",
        n_threads: int | None = None,
    ) -> None:
        super().__init__(value_range, filtration, superlevel, homology_dims, spatial_dims,
                         reduction, n_threads)
        if not 1 <= p < math.inf:
            raise ValueError("p must be at least 1 and finite")
        if not q >= 1:
            raise ValueError("q must be at least 1")
        try:  # Report a missing package now, not in the first training step.
            from . import distance  # noqa: F401
        except ImportError as error:
            raise ImportError("WassersteinLoss requires POT (`ot`) and SciPy.") from error
        self.p = float(p)
        self.q = float(q)

    def _map_loss(self, maps: tuple[torch.Tensor, ...], n_threads: int) -> torch.Tensor:
        from .distance import wasserstein_distance

        low, high = self.value_range
        x, target = (self._intervals(m, n_threads) for m in maps)
        total = x.new_zeros(())
        for dim in self.homology_dims:
            points = [ph[ph[:, 0] == dim, 1:3] / (high - low) for ph in (x, target)]
            total = total + wasserstein_distance(
                *points, p=self.p, q=self.q, num_iter_max=10_000_000, return_pth_power=True)
        return total


class TotalPersistenceLoss(_MapLoss):
    """Penalize the lifetimes of all but the longest intervals of images.

    It removes small components, loops and voids from images with any real
    values, for example next to a loss that keeps the image close to the data.

    Parameters
    ----------
    keep : sequence of int
        Number of the longest finite intervals to leave alone, starting at H0.
        Omitted higher degrees are ignored. The infinite interval of H0, the
        component of the minimum, is never penalized and does not count.
    filtration : {"V", "T"}
        Use vertices (V) or top-dimensional cells (T) for the values.
    superlevel : bool
        Take high values first, as for a bright foreground.
    power : float
        Sum ``lifetime ** power``; at least 1.
    spatial_dims, reduction, n_threads
        As in ``TopologicalLoss``.
    """

    def __init__(
        self,
        keep: Sequence[int] = (0, 0),
        filtration: str = "V",
        *,
        superlevel: bool = False,
        power: float = 2.0,
        spatial_dims: int = 2,
        reduction: str = "mean",
        n_threads: int | None = None,
    ) -> None:
        super().__init__(filtration, spatial_dims, reduction, n_threads)
        self.keep = _check_counts(keep, self.spatial_dims, "keep")
        if not 1 <= power < float("inf"):
            raise ValueError("power must be at least 1 and finite")
        self.superlevel = bool(superlevel)
        self.power = float(power)

    def _map_loss(self, maps: tuple[torch.Tensor, ...], n_threads: int) -> torch.Tensor:
        x, = maps
        ph = compute_ph(-x if self.superlevel else x, filtration=self.filtration,
                        maxdim=len(self.keep) - 1, n_threads=n_threads)
        ph = ph[torch.isfinite(ph[:, 1]) & torch.isfinite(ph[:, 2])]
        lengths = ph[:, 2] - ph[:, 1]
        penalized = torch.ones_like(lengths, dtype=torch.bool)
        for dim, count in enumerate(self.keep):
            penalized[_longest(lengths, torch.where(ph[:, 0] == dim)[0], count)] = False
        return lengths[penalized].pow(self.power).sum()

    def forward(
        self, input: torch.Tensor, *, executor: ThreadPoolExecutor | None = None
    ) -> torch.Tensor:
        """Score ``input``. ``executor`` is as in ``TopologicalLoss``."""
        self._check_input(input, "input")
        return self._reduce((input,), executor)
