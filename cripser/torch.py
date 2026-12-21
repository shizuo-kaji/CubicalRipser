"""Differentiable cubical persistence and a loss for segmentation probabilities."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from numbers import Integral
from typing import Callable, Iterable, Iterator, Sequence

import torch

from .torch_utils import _check_mps_shape, _to_device, compute_ph_torch, finite_lifetimes
from .vectorization import persistence_image

compute_ph = compute_ph_torch
__all__ = [
    "compute_ph", "compute_ph_batch", "compute_ph_torch", "finite_lifetimes", "persistence_image",
    "TopologicalLoss",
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
    function: Callable[[torch.Tensor, int], torch.Tensor],
    maps: Iterable[torch.Tensor],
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
    ThreadPoolExecutor processes CPU maps concurrently with one native
    worker per map by default. Set ``n_threads`` to override either default.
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
            n_threads=workers, critical=critical, coeff=coeff,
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


class TopologicalLoss(torch.nn.Module):
    """Penalize deviations from target Betti numbers in foreground probabilities.

    Parameters
    ----------
    target_betti : sequence of int
        Target feature counts starting at H0. Omitted higher degrees are ignored.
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
    ) -> None:
        super().__init__()
        if not isinstance(spatial_dims, Integral) or spatial_dims not in (2, 3):
            raise ValueError("spatial_dims must be 2 for images or 3 for volumes")
        if not isinstance(filtration, str) or filtration.upper() not in {"V", "T"}:
            raise ValueError("filtration must be 'V' or 'T'")
        counts = tuple(target_betti)
        if not 1 <= len(counts) <= spatial_dims:
            raise ValueError("target_betti must have between 1 and spatial_dims entries")
        if any(isinstance(k, bool) or not isinstance(k, Integral) or k < 0 for k in counts):
            raise ValueError("target_betti must contain nonnegative integers")
        if reduction not in ("mean", "sum", "none"):
            raise ValueError("reduction must be 'mean', 'sum' or 'none'")
        self.target_betti = tuple(map(int, counts))
        self.filtration = filtration.upper()
        self.spatial_dims = int(spatial_dims)
        self.reduction = reduction
        self.n_threads = _check_threads(n_threads)

    def _map_loss(self, p: torch.Tensor, n_threads: int) -> torch.Tensor:
        # PH runs on the CPU. Keep the diagram there and transfer only the loss back.
        ph = compute_ph(-p.cpu(), filtration=self.filtration,
                        maxdim=len(self.target_betti) - 1, n_threads=n_threads)
        death = ph[:, 2]
        lengths = torch.where(torch.isinf(death), 0.0, death) - ph[:, 1]
        target = torch.zeros_like(lengths)
        missing = 0
        for dim, count in enumerate(self.target_betti):
            if count:
                rows = torch.where(ph[:, 0] == dim)[0]
                k = min(count, rows.numel())
                longest = lengths.detach()[rows].topk(k, sorted=False).indices
                target[rows[longest]] = 1
                missing += count - k
        return (lengths - target).square().sum() + missing

    def forward(
        self,
        probabilities: torch.Tensor,
        *,
        executor: ThreadPoolExecutor | None = None,
    ) -> torch.Tensor:
        """Score foreground probabilities in [0, 1].

        Pass a reusable ThreadPoolExecutor to compute independent maps
        concurrently. The caller owns the pool. Run backward on the result.
        """
        threads = _map_threads(self.n_threads, executor)
        if not isinstance(probabilities, torch.Tensor) or not probabilities.is_floating_point():
            raise TypeError("probabilities must be a floating point tensor")
        if not self.spatial_dims <= probabilities.ndim <= self.spatial_dims + 2:
            raise ValueError("expected spatial_dims axes plus optional batch and channel axes")
        if 0 in probabilities.shape[-self.spatial_dims:]:
            raise ValueError("spatial axes must be nonempty")
        dtype = torch.promote_types(probabilities.dtype, torch.float32)
        if probabilities.numel() == 0:
            if self.reduction == "none":
                axes = tuple(range(-self.spatial_dims, 0))
                return probabilities.sum(dim=axes, dtype=dtype)
            return probabilities.sum(dtype=dtype)
        # Stage a parallel batch on the caller's device stream. In serial
        # mode transfer one map at a time to bound host memory for volumes.
        x = probabilities.cpu() if executor is not None else probabilities
        low, high = torch.aminmax(x.detach())
        if not ((low >= 0) & (high <= 1)):
            raise ValueError("probabilities must be finite and in [0, 1]")

        leading = x.shape[:-self.spatial_dims]
        if not leading:
            result = self._map_loss(x, threads)
        else:
            # Unbind assembles the gradient once per axis. Repeated indexing
            # creates a full-sized gradient buffer for each selected map.
            maps = x.unbind() if len(leading) == 1 else (
                channel for sample in x.unbind() for channel in sample.unbind()
            )
            if executor is None:
                losses = [self._map_loss(p, threads) for p in maps]
            else:
                losses = list(_parallel_map(executor, self._map_loss, maps, threads))
            result = torch.stack(losses)
            if self.reduction == "mean":
                result = result.mean()
            elif self.reduction == "sum":
                result = result.sum()
            else:
                result = result.reshape(leading)
        if probabilities.device.type == "mps":
            return _to_device(result, probabilities.device)
        return result.to(device=probabilities.device, dtype=dtype)
