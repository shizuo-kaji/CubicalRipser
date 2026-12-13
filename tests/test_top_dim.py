"""top_dim=True against the top dimension of the full computation.

The shortcut computes by duality, in which the counterpart of a value at
-DBL_MAX or -inf (DBL_MAX or +inf with embedded=True) never enters.  Such
input is computed in full; these tests compare the two on it.
"""

import numpy as np
import pytest

from cripser import compute_ph

D = np.finfo(np.float64).max
FILTRATIONS = ["V", "T"]


def _top_and_full(arr, **kwargs):
    top = compute_ph(arr, top_dim=True, **kwargs)
    full = compute_ph(arr, maxdim=arr.ndim - 1, **kwargs)
    full = full[full[:, 0] == arr.ndim - 1]
    return sorted(map(tuple, top[:, :3].tolist())), sorted(map(tuple, full[:, :3].tolist()))


RING = np.full((3, 3), np.inf)
RING[1, 1] = 0.0


@pytest.mark.parametrize("filtration", FILTRATIONS)
@pytest.mark.parametrize("threshold", [None, 1.0, -D])
@pytest.mark.parametrize("embedded", [False, True])
def test_ring_entering_at_minus_inf(filtration, threshold, embedded):
    # A ring that enters first, at -inf, around a hole filled at 0: the ring
    # at -inf, or at +inf embedded, which negates it.
    arr = RING if embedded else -RING
    top, full = _top_and_full(arr, filtration=filtration, embedded=embedded, threshold=threshold)
    assert any(birth == -np.inf for _, birth, _ in full)
    assert top == full


@pytest.mark.parametrize("filtration", FILTRATIONS)
def test_torus_classes_born_at_minus_inf(filtration):
    arr = np.array([[-np.inf, -np.inf], [-np.inf, 1.0]])
    top, full = _top_and_full(arr, filtration=filtration, periodic=True, threshold=1.0)
    assert any(birth == -np.inf for _, birth, _ in full)
    assert top == full


@pytest.mark.parametrize("filtration", FILTRATIONS)
@pytest.mark.parametrize("embedded", [False, True])
def test_extreme_values(filtration, embedded):
    rng = np.random.default_rng(2026)
    pool = np.array([-np.inf, -D, -1.0, 0.0, 1.0, D, np.inf])
    for _ in range(60):
        d = int(rng.integers(2, 5))
        shape = tuple(int(rng.integers(2, 4)) for _ in range(d))
        arr = rng.choice(pool, size=shape)
        periodic = [bool(p) for p in rng.integers(0, 2, size=d)]
        threshold = [None, 0.5, -D][int(rng.integers(3))]
        top, full = _top_and_full(
            arr, filtration=filtration, embedded=embedded, periodic=periodic, threshold=threshold
        )
        assert top == full, (arr.tolist(), periodic, threshold)


@pytest.mark.parametrize("filtration", FILTRATIONS)
@pytest.mark.parametrize("embedded", [False, True])
@pytest.mark.parametrize("order", ["C", "F"])
def test_ring_past_the_first_block(filtration, embedded, order):
    # The ring lies beyond the first 4096 values in memory, in either order.
    arr = np.ones((70, 70))
    arr[66:69, 66:69] = -np.inf
    arr[67, 67] = 0.0
    if embedded:
        arr = -arr
    arr = np.asarray(arr, order=order)
    top, full = _top_and_full(arr, filtration=filtration, embedded=embedded)
    assert any(birth == -np.inf for _, birth, _ in full)
    assert top == full
