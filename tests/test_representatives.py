"""Regression tests for optional homology-cycle representatives."""

from collections import Counter

import numpy as np
import pytest

import cripser


def _annulus() -> np.ndarray:
    """A small planar filtration with one finite H_1 interval."""
    arr = np.ones((7, 7), dtype=np.float64)
    arr[1:6, 1:6] = 0.0
    arr[2:5, 2:5] = 1.0
    return arr


def _boundary_mod_2(chain: list[list[int]]) -> Counter[tuple[int, int, int]]:
    """Return the F_2 boundary of a planar 1-chain encoded by the API."""
    boundary: Counter[tuple[int, int, int]] = Counter()
    for x, y, z, cell_type in chain:
        if cell_type == 0:  # x-edge
            endpoints = ((x, y, z), (x + 1, y, z))
        elif cell_type == 1:  # y-edge
            endpoints = ((x, y, z), (x, y + 1, z))
        else:  # A planar representative must not contain an out-of-plane edge.
            raise AssertionError(f"unexpected cell type in planar cycle: {cell_type}")
        for vertex in endpoints:
            boundary[vertex] ^= 1
            if boundary[vertex] == 0:
                del boundary[vertex]
    return boundary


def test_representatives_return_closed_homology_cycles(compute_ph_raw):
    arr = _annulus()

    default_pairs = compute_ph_raw(arr, maxdim=1)
    disabled_pairs = compute_ph_raw(arr, maxdim=1, representatives=False)
    pairs, cycles = compute_ph_raw(arr, maxdim=1, representatives=True)

    # The default (optimized cohomology) path retains its public result and
    # return type; direct homology reduction is only entered when requested.
    assert isinstance(disabled_pairs, np.ndarray)
    np.testing.assert_array_equal(default_pairs, disabled_pairs)
    np.testing.assert_array_equal(default_pairs, pairs)
    assert len(cycles) == len(pairs)

    h1 = [
        cycle
        for pair, cycle in zip(pairs, cycles)
        if int(pair[0]) == 1 and pair[2] > pair[1]
    ]
    assert h1
    assert _boundary_mod_2(h1[0]) == Counter()


@pytest.mark.parametrize("shape", [(1, 9), (9, 1)])
@pytest.mark.parametrize("order", ["C", "F"])
def test_representatives_of_an_image_one_pixel_wide(compute_ph_raw, shape, order):
    values = np.random.default_rng(0).random(9)
    arr = np.asarray(values.reshape(shape), order=order)

    default_pairs = compute_ph_raw(arr)
    pairs, cycles = compute_ph_raw(arr, representatives=True)

    np.testing.assert_array_equal(default_pairs, pairs)
    assert len(cycles) == len(pairs)

    # The strip has the persistence of the 1D input, with the coordinates on
    # the strip's axis.
    expected = compute_ph_raw(values)
    if shape[0] == 1:
        expected[:, [3, 4, 6, 7]] = expected[:, [4, 3, 7, 6]]
    np.testing.assert_array_equal(pairs, expected)

    # Only H_0: each cycle is a single vertex (a closed 0-chain).
    for pair, cycle in zip(pairs, cycles):
        assert int(pair[0]) == 0
        assert len(cycle) == 1
        x, y, _, _ = cycle[0]
        if compute_ph_raw is cripser.computePH:  # V-construction: the vertex is the pixel
            assert arr[x, y] == pair[1]


def test_compute_ph_wrapper_preserves_representative_alignment():
    pairs, cycles = cripser.compute_ph(_annulus(), maxdim=1, representatives=True)

    assert pairs.ndim == 2
    assert len(cycles) == len(pairs)


def test_representatives_reject_alexander_top_dim_shortcut():
    with pytest.raises(ValueError, match="top_dim"):
        cripser.computePH(_annulus(), maxdim=1, top_dim=True, representatives=True)


def test_three_dimensional_representative_is_a_closed_h2_cycle():
    n = 5
    coords = np.arange(n, dtype=float)
    x, y, z = np.meshgrid(coords, coords, coords, indexing="ij")
    center = (n - 1) / 2.0
    shell = np.abs(np.sqrt((x - center) ** 2 + (y - center) ** 2 + (z - center) ** 2) - center) <= 0.85
    arr = np.where(shell, 0.0, 1.0)

    pairs, cycles = cripser.computePH(arr, maxdim=2, representatives=True)
    h2 = next(
        cycle
        for pair, cycle in zip(pairs, cycles)
        if int(pair[0]) == 2 and pair[2] > pair[1]
    )

    # Cubical faces of xy, zx, and yz squares respectively. Coefficients are
    # in F_2, so every boundary edge must occur an even number of times.
    boundary: Counter[tuple[int, int, int, int]] = Counter()
    for x, y, z, cell_type in h2:
        if cell_type == 0:  # xy
            faces = ((x, y, z, 1), (x + 1, y, z, 1), (x, y, z, 0), (x, y + 1, z, 0))
        elif cell_type == 1:  # zx
            faces = ((x, y, z, 2), (x + 1, y, z, 2), (x, y, z, 0), (x, y, z + 1, 0))
        elif cell_type == 2:  # yz
            faces = ((x, y, z, 2), (x, y + 1, z, 2), (x, y, z, 1), (x, y, z + 1, 1))
        else:
            raise AssertionError(f"unexpected square type: {cell_type}")
        for edge in faces:
            boundary[edge] ^= 1
            if boundary[edge] == 0:
                del boundary[edge]

    assert boundary == Counter()


def _bits(table: np.ndarray) -> np.ndarray:
    """The bit patterns of a table, so that -0.0 and 0.0 differ."""
    return np.ascontiguousarray(table).view(np.uint64)


def _check_against_default(compute_ph_raw, arr, **kwargs):
    """Representatives leave the table unchanged and give one cycle per row."""
    default_pairs = compute_ph_raw(arr, **kwargs)
    pairs, cycles = compute_ph_raw(arr, representatives=True, **kwargs)
    np.testing.assert_array_equal(_bits(pairs), _bits(default_pairs))
    assert len(cycles) == len(pairs)
    return pairs, cycles


# Embedded, a zero pixel becomes -0.0, at a threshold of 0.0.  The planar path
# reported a class that never dies with death -0.0, the value of the cell at
# the threshold, where the direct reduction has the threshold, 0.0; matching
# the two by bit pattern raised "did not reproduce a persistence interval".
@pytest.mark.parametrize("periodic", [False, [False, True], [True, False], True])
@pytest.mark.parametrize("threshold", [0.0, -0.0])
def test_representatives_of_an_embedded_image_at_a_zero_threshold(
    compute_ph_raw, periodic, threshold
):
    _check_against_default(
        compute_ph_raw, np.zeros((2, 2)), maxdim=1, embedded=True,
        periodic=periodic, threshold=threshold,
    )


# Ties of -0.0 and 0.0: the two reductions can take a cell's birth from
# different vertices (V) or top cells (T), with different signs of zero.
@pytest.mark.parametrize("shape", [(13, 30), (31,), (5, 6, 4)])
@pytest.mark.parametrize("embedded", [False, True])
@pytest.mark.parametrize("threshold", [None, 0.0, -0.0, 1.0])
@pytest.mark.parametrize("order", ["C", "F"])
def test_representatives_with_signed_zeros(compute_ph_raw, shape, embedded, threshold, order):
    rng = np.random.default_rng(5)
    arr = np.asarray(rng.choice([-1.0, -0.0, 0.0, 1.0], shape), order=order)
    kwargs = {"maxdim": len(shape) - 1, "embedded": embedded}
    if threshold is not None:
        kwargs["threshold"] = threshold
    pairs, cycles = _check_against_default(compute_ph_raw, arr, **kwargs)
    if len(shape) == 2:
        for pair, cycle in zip(pairs, cycles):
            if int(pair[0]) == 1:
                assert _boundary_mod_2(cycle) == Counter()


@pytest.mark.parametrize("shape", [(9,), (6, 7), (4, 5, 3)])
@pytest.mark.parametrize("order", ["C", "F"])
def test_representatives_reject_nan(compute_ph_raw, shape, order):
    arr = np.asarray(np.random.default_rng(6).random(shape), order=order)
    arr.flat[arr.size // 2] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        compute_ph_raw(arr, maxdim=len(shape) - 1, representatives=True)
    # Without representatives the input is computed as before.
    compute_ph_raw(arr, maxdim=len(shape) - 1)


# A 1D input has cells on y as well: a second row of vertices under the
# T-construction.  The reduction took faces along x only, so the rows stayed
# apart and it found more components than the persistence computation.
# Embedded, the input is padded on x only, at both ends (or not at all on the
# circle).
@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("embedded", [False, True])
@pytest.mark.parametrize("threshold", [None, -0.5, 0.5])
def test_representatives_of_a_1d_input(compute_ph_raw, periodic, embedded, threshold):
    arr = np.random.default_rng(8).random(17)
    kwargs = {"maxdim": 1, "embedded": embedded, "periodic": periodic}
    if threshold is not None:
        kwargs["threshold"] = threshold
    pairs, cycles = _check_against_default(compute_ph_raw, arr, **kwargs)
    for pair, cycle in zip(pairs, cycles):
        if int(pair[0]) == 0:
            assert len(cycle) == 1
            continue
        # The class around the circle: a closed chain, x wrapping at 17.
        boundary: Counter[tuple[int, int]] = Counter()
        for x, y, _, cell_type in cycle:
            for vertex in ((x, y), ((x + 1) % 17, y) if cell_type == 0 else (x, y + 1)):
                boundary[vertex] ^= 1
        assert all(v == 0 for v in boundary.values())


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("embedded", [False, True])
def test_representatives_of_a_1d_input_agree_for_v_and_t(periodic, embedded):
    arr = np.random.default_rng(8).random(17)
    kwargs = {"maxdim": 1, "embedded": embedded, "periodic": periodic, "representatives": True}
    v_pairs, _ = cripser.computePH(arr, **kwargs)
    t_pairs, _ = cripser.computePH_T(arr, **kwargs)
    order = lambda t: t[np.lexsort(t.T[::-1])]
    np.testing.assert_array_equal(order(v_pairs), order(t_pairs))
