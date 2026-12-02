"""Persistent homology with periodic boundaries (computation on a torus).

Along a periodic axis the two ends of the array are adjacent.  The results are
compared with GUDHI's PeriodicCubicalComplex when it is installed, and checked
against properties that need no other library: the Betti numbers of the
torus, invariance under cyclic shifts, the values at the creator and
destroyer voxels, the memory layout, the threshold, closed representative
cycles, and duality (top_dim, and the embedded other construction).
"""

import itertools
import os
import subprocess
from collections import Counter
from math import comb
from pathlib import Path

import numpy as np
import pytest

import cripser
from cripser import compute_ph, datasets

FILTRATIONS = ["V", "T"]


def _diagrams(table, maxdim):
    return [
        np.array(sorted(map(tuple, table[table[:, 0] == d][:, 1:3]))).reshape(-1, 2)
        for d in range(maxdim + 1)
    ]


def _assert_same_diagrams(a, b):
    assert [len(x) for x in a] == [len(y) for y in b]
    for x, y in zip(a, b):
        assert np.array_equal(x, y)


def _coords(table, ndim):
    num_axes = (table.shape[1] - 3) // 2
    creator = table[:, 3:3 + ndim].astype(np.int64)
    destroyer = table[:, 3 + num_axes:3 + num_axes + ndim].astype(np.int64)
    return creator, destroyer


@pytest.mark.parametrize("filtration", FILTRATIONS)
@pytest.mark.parametrize(
    "shape", [(7,), (5, 6), (2, 2), (4, 5, 3), (2, 3, 2), (3, 4, 3, 3)]
)
def test_essential_classes_are_those_of_the_torus(filtration, shape):
    arr = datasets.uniform_noise(shape, seed=0)
    d = arr.ndim
    table = compute_ph(arr, filtration=filtration, maxdim=d, periodic=True)
    essential = [int(np.sum((table[:, 0] == k) & np.isinf(table[:, 2]))) for k in range(d + 1)]
    assert essential == [comb(d, k) for k in range(d + 1)]
    # The top class is born when the last top cell enters.
    top = table[table[:, 0] == d]
    assert top[0, 1] == arr.max()


@pytest.mark.parametrize("filtration", FILTRATIONS)
@pytest.mark.parametrize(
    "shape, periodic, betti",
    [
        ((6, 5), (False, True), [1, 1]),  # annulus
        ((5, 6, 4), (True, False, True), [1, 2, 1]),  # 2-torus times an interval
        ((5, 4, 3, 4), (False, False, False, True), [1, 1, 0, 0]),
    ],
)
def test_selected_periodic_axes(filtration, shape, periodic, betti):
    arr = datasets.uniform_noise(shape, seed=1)
    table = compute_ph(arr, filtration=filtration, maxdim=4, periodic=periodic)
    # Without every axis periodic there is no class in dimension arr.ndim.
    assert table[:, 0].max() <= arr.ndim - 1
    essential = [int(np.sum((table[:, 0] == k) & np.isinf(table[:, 2]))) for k in range(arr.ndim)]
    assert essential == betti


def _gudhi_diagrams(gd, arr, filtration, periodic, maxdim):
    if filtration == "V":
        cc = gd.PeriodicCubicalComplex(vertices=arr, periodic_dimensions=list(periodic))
    else:
        cc = gd.PeriodicCubicalComplex(top_dimensional_cells=arr, periodic_dimensions=list(periodic))
    cc.persistence(homology_coeff_field=2, min_persistence=0)
    diagrams = []
    for d in range(maxdim + 1):
        iv = np.asarray(cc.persistence_intervals_in_dimension(d)).reshape(-1, 2)
        iv = iv[iv[:, 0] != iv[:, 1]]
        diagrams.append(np.array(sorted(map(tuple, iv))).reshape(-1, 2))
    return diagrams


@pytest.mark.parametrize("filtration", FILTRATIONS)
@pytest.mark.parametrize("levels", [None, 3])
@pytest.mark.parametrize("shape", [(9,), (6, 7), (2, 5), (5, 4, 6), (2, 2, 2), (3, 3, 2, 3)])
def test_matches_gudhi(filtration, levels, shape):
    gd = pytest.importorskip("gudhi", reason="GUDHI is required for this comparison")
    rng = np.random.default_rng(2)
    for periodic in itertools.product([False, True], repeat=len(shape)):
        if not any(periodic):
            continue
        arr = datasets.uniform_noise(shape, levels=levels, seed=rng)
        maxdim = arr.ndim if all(periodic) else arr.ndim - 1
        table = compute_ph(arr, filtration=filtration, maxdim=maxdim, periodic=periodic)
        expected = _gudhi_diagrams(gd, arr, filtration, periodic, maxdim)
        _assert_same_diagrams(_diagrams(table, maxdim), expected)


@pytest.mark.parametrize("filtration", FILTRATIONS)
@pytest.mark.parametrize("levels", [None, 3])
@pytest.mark.parametrize(
    "shape, periodic",
    [
        ((1, 9), (False, True)),  # a circle (V) or a ring of pixels (T)
        ((9, 1), (True, False)),
        ((2, 33000), (True, True)),  # longer than the 15-bit cell encoding
        ((33000, 2), (True, False)),
    ],
)
def test_strips_and_long_axes_match_gudhi(filtration, levels, shape, periodic):
    gd = pytest.importorskip("gudhi", reason="GUDHI is required for this comparison")
    arr = datasets.uniform_noise(shape, levels=levels, seed=16)
    maxdim = 2 if all(periodic) else 1
    table = compute_ph(arr, filtration=filtration, maxdim=maxdim, periodic=periodic)
    expected = _gudhi_diagrams(gd, arr, filtration, periodic, maxdim)
    _assert_same_diagrams(_diagrams(table, maxdim), expected)


@pytest.mark.parametrize("filtration", FILTRATIONS)
def test_only_1d_periodic_input_has_the_axis_limit(filtration):
    # 2D input is computed by the dedicated 2D algorithm, which is not bound
    # by the 15-bit cell encoding; 1D input by the general algorithm.
    arr = datasets.uniform_noise((2, 33000), seed=17)
    table = compute_ph(arr, filtration=filtration, maxdim=2, periodic=True)
    essential = [int(np.sum((table[:, 0] == k) & np.isinf(table[:, 2]))) for k in range(3)]
    assert essential == [1, 2, 1]
    with pytest.raises(ValueError, match="32760"):
        compute_ph(arr[0], filtration=filtration, periodic=True)


@pytest.mark.parametrize("filtration", FILTRATIONS)
@pytest.mark.parametrize("shape", [(11,), (7, 8), (5, 4, 6), (3, 4, 3, 4)])
def test_cyclic_shift_moves_the_locations(filtration, shape):
    # Distinct values: each creator and destroyer voxel is the unique voxel
    # with the birth or death value, so it moves with the shift.
    arr = datasets.uniform_noise(shape, seed=3)
    shift = tuple(range(1, arr.ndim + 1))
    rolled = np.roll(arr, shift, axis=tuple(range(arr.ndim)))
    a = compute_ph(arr, filtration=filtration, maxdim=arr.ndim, periodic=True)
    b = compute_ph(rolled, filtration=filtration, maxdim=arr.ndim, periodic=True)
    a = a[np.lexsort((a[:, 2], a[:, 1], a[:, 0]))]
    b = b[np.lexsort((b[:, 2], b[:, 1], b[:, 0]))]
    np.testing.assert_array_equal(a[:, :3], b[:, :3])
    n = np.array(arr.shape)
    ca, da = _coords(a, arr.ndim)
    cb, db = _coords(b, arr.ndim)
    np.testing.assert_array_equal((ca + shift) % n, cb)
    finite = np.isfinite(a[:, 2])
    np.testing.assert_array_equal((da[finite] + shift) % n, db[finite])


@pytest.mark.parametrize("filtration", FILTRATIONS)
@pytest.mark.parametrize("levels", [None, 4])
@pytest.mark.parametrize("shape", [(10,), (9, 8), (2, 6), (5, 6, 4), (3, 4, 3, 3)])
def test_creator_and_destroyer_hold_the_birth_and_death(filtration, levels, shape):
    arr = datasets.uniform_noise(shape, levels=levels, seed=4)
    table = compute_ph(arr, filtration=filtration, maxdim=arr.ndim, periodic=True)
    creator, destroyer = _coords(table, arr.ndim)
    assert np.all((creator >= 0) & (creator < arr.shape))
    np.testing.assert_array_equal(arr[tuple(creator.T)], table[:, 1])
    finite = np.isfinite(table[:, 2])
    d = destroyer[finite]
    assert np.all((d >= 0) & (d < arr.shape))
    np.testing.assert_array_equal(arr[tuple(d.T)], table[finite, 2])
    assert np.all(destroyer[~finite] == -1)


@pytest.mark.parametrize("filtration", FILTRATIONS)
@pytest.mark.parametrize("shape", [(6, 7), (5, 4, 6), (3, 4, 3, 2)])
def test_memory_layout_does_not_matter(filtration, shape):
    arr = datasets.uniform_noise(shape, levels=5, seed=5)
    periodic = [True, False] * 2
    periodic = periodic[: arr.ndim]
    c = compute_ph(np.ascontiguousarray(arr), filtration=filtration, periodic=periodic)
    f = compute_ph(np.asfortranarray(arr), filtration=filtration, periodic=periodic)
    np.testing.assert_array_equal(c, f)


@pytest.mark.parametrize("filtration", FILTRATIONS)
def test_forms_of_the_periodic_argument(filtration):
    arr = datasets.uniform_noise((6, 5, 4), seed=6)
    every = compute_ph(arr, filtration=filtration, periodic=True)
    for form in ([True] * 3, (1, 1, 1), np.ones(3, dtype=bool)):
        np.testing.assert_array_equal(compute_ph(arr, filtration=filtration, periodic=form), every)
    none = compute_ph(arr, filtration=filtration)
    for form in (False, [False] * 3):
        np.testing.assert_array_equal(compute_ph(arr, filtration=filtration, periodic=form), none)
    fn = cripser.computePH if filtration == "V" else cripser.computePH_T
    np.testing.assert_array_equal(fn(arr, periodic=np.True_), fn(arr, periodic=True))


@pytest.mark.parametrize("filtration", FILTRATIONS)
@pytest.mark.parametrize("shape", [(30,), (12, 13), (6, 7, 5), (4, 5, 3, 4)])
def test_threshold_truncates_the_periodic_filtration(filtration, shape):
    arr = datasets.uniform_noise(shape, seed=7)
    t = 0.6
    full = compute_ph(arr, filtration=filtration, maxdim=arr.ndim, periodic=True)
    cut = compute_ph(arr, filtration=filtration, maxdim=arr.ndim, periodic=True, threshold=t)
    kept = full[full[:, 1] < t]
    expected = sorted(zip(kept[:, 0], kept[:, 1], np.minimum(kept[:, 2], t)))
    assert sorted(map(tuple, cut[:, :3])) == expected
    _, destroyer = _coords(cut, arr.ndim)
    assert np.all(destroyer[cut[:, 2] == t] == -1)


# Axes spanned by each cell type in the 3-axis encoding of cycles
# (dim 1: x y z; dim 2: xy zx yz; dim 3: xyz).
_AXES = {1: [(0,), (1,), (2,)], 2: [(0, 1), (0, 2), (1, 2)], 3: [(0, 1, 2)]}


def _boundary_on_torus(cycle, dim, lengths):
    boundary = Counter()
    for x, y, z, m in cycle:
        axes = _AXES[dim][m]
        for a in axes:
            face_axes = tuple(b for b in axes if b != a)
            face_type = _AXES[dim - 1].index(face_axes) if dim > 1 else 0
            for side in (0, 1):
                c = [x, y, z]
                c[a] = (c[a] + side) % lengths[a]
                boundary[(*c, face_type)] ^= 1
    return {cell for cell, odd in boundary.items() if odd}


@pytest.mark.parametrize("filtration", FILTRATIONS)
@pytest.mark.parametrize("shape", [(8,), (6, 7), (2, 3), (4, 3, 5)])
def test_representatives_are_closed_cycles_on_the_torus(filtration, shape):
    arr = datasets.uniform_noise(shape, levels=6, seed=8)
    table, cycles = compute_ph(
        arr, filtration=filtration, maxdim=arr.ndim, periodic=True, representatives=True
    )
    assert len(cycles) == len(table)
    np.testing.assert_array_equal(
        table, compute_ph(arr, filtration=filtration, maxdim=arr.ndim, periodic=True)
    )
    # Axes beyond the input's are not periodic: no wrapping on them (1D input
    # under the T-construction is a strip with two rows of vertices).
    lengths = list(arr.shape) + [2**31] * (3 - arr.ndim)
    for row, cycle in zip(table, cycles):
        dim = int(row[0])
        if dim > 0:
            assert _boundary_on_torus(cycle, dim, lengths) == set()
    # The top class is carried by every top cell.
    top = [c for row, c in zip(table, cycles) if row[0] == arr.ndim]
    assert len(top) == 1 and len(top[0]) == arr.size


def _rows(table):
    return sorted(map(tuple, table[:, :3]))


@pytest.mark.parametrize("filtration", FILTRATIONS)
@pytest.mark.parametrize("embedded", [False, True])
@pytest.mark.parametrize("levels", [None, 3])
@pytest.mark.parametrize("shape", [(6, 7), (2, 5), (5, 4, 6), (2, 3, 2), (3, 3, 2, 3)])
def test_top_dim_equals_the_top_dimension(filtration, embedded, levels, shape):
    # top_dim computes dimension d - 1 by duality, on the torus that the
    # periodic axes form (times the other axes).
    rng = np.random.default_rng(13)
    d = len(shape)
    for periodic in itertools.product([False, True], repeat=d):
        if not any(periodic):
            continue
        arr = datasets.uniform_noise(shape, levels=levels, seed=rng)
        for threshold in (None, 0.5 if levels is None else 1.0):
            kwargs = dict(
                filtration=filtration, periodic=periodic, embedded=embedded, threshold=threshold
            )
            full = compute_ph(arr, maxdim=d, **kwargs)
            top = compute_ph(arr, top_dim=True, **kwargs)
            assert _rows(top) == _rows(full[full[:, 0] == d - 1]), (periodic, threshold)


@pytest.mark.parametrize("filtration", FILTRATIONS)
@pytest.mark.parametrize("levels", [None, 4])
@pytest.mark.parametrize("shape", [(9, 8), (2, 6), (5, 6, 4), (3, 4, 3, 3)])
def test_top_dim_creator_and_destroyer_hold_the_birth_and_death(filtration, levels, shape):
    arr = datasets.uniform_noise(shape, levels=levels, seed=14)
    for periodic in (True, [True] + [False] * (arr.ndim - 1)):
        table = compute_ph(arr, filtration=filtration, top_dim=True, periodic=periodic)
        creator, destroyer = _coords(table, arr.ndim)
        np.testing.assert_array_equal(arr[tuple(creator.T)], table[:, 1])
        finite = np.isfinite(table[:, 2])
        np.testing.assert_array_equal(arr[tuple(destroyer[finite].T)], table[finite, 2])
        assert np.all(destroyer[~finite] == -1)


@pytest.mark.parametrize("filtration", FILTRATIONS)
@pytest.mark.parametrize("levels", [None, 4])
@pytest.mark.parametrize("shape", [(6, 7), (2, 5), (5, 4, 6), (3, 3, 2, 3)])
def test_finite_intervals_are_dual(filtration, levels, shape):
    # The finite intervals of one construction in dimension k are those of the
    # other construction, embedded, in dimension d - 1 - k, with (birth, death)
    # mapped to (-death, -birth).  The embedding pads only the axes that are
    # not periodic; classes born in it (at -DBL_MAX) have no counterpart.
    rng = np.random.default_rng(15)
    d = len(shape)
    other = "T" if filtration == "V" else "V"
    for periodic in itertools.product([False, True], repeat=d):
        if not any(periodic):
            continue
        arr = datasets.uniform_noise(shape, levels=levels, seed=rng)
        primal = compute_ph(arr, filtration=filtration, maxdim=d, periodic=periodic)
        dual = compute_ph(arr, filtration=other, maxdim=d, periodic=periodic, embedded=True)
        for k in range(d):
            x = primal[(primal[:, 0] == k) & np.isfinite(primal[:, 2])][:, 1:3]
            keep = (dual[:, 0] == d - 1 - k) & np.isfinite(dual[:, 2]) & (dual[:, 1] > -1e300)
            y = -dual[keep][:, [2, 1]]
            assert sorted(map(tuple, x)) == sorted(map(tuple, y)), (periodic, k)


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"periodic": [True, False, True]}, ValueError),
        ({"periodic": "yes"}, TypeError),
    ],
)
@pytest.mark.parametrize("filtration", FILTRATIONS)
def test_invalid_periodic_settings(filtration, kwargs, error):
    arr = datasets.uniform_noise((5, 6), seed=9)
    with pytest.raises(error):
        compute_ph(arr, filtration=filtration, **kwargs)


@pytest.mark.parametrize("filtration", FILTRATIONS)
def test_a_periodic_axis_needs_two_entries(filtration):
    arr = datasets.uniform_noise((1, 6), seed=10)
    with pytest.raises(ValueError, match="length 1"):
        compute_ph(arr, filtration=filtration, periodic=True)
    # The other axis alone may be periodic.
    table = compute_ph(arr, filtration=filtration, periodic=[False, True])
    assert np.sum(np.isinf(table[:, 2])) == 2  # a circle: one H_0 and one H_1 class


def test_compute_ph_torch_passes_periodic():
    torch = pytest.importorskip("torch")
    from cripser import compute_ph_torch

    arr = datasets.uniform_noise((6, 7), seed=11)
    tensor = torch.tensor(arr, requires_grad=True)
    ph = compute_ph_torch(tensor, maxdim=2, periodic=True)
    np.testing.assert_array_equal(ph.detach().numpy(), compute_ph(arr, maxdim=2, periodic=True))
    finite = torch.isfinite(ph[:, 2])
    (ph[finite, 2] - ph[finite, 1]).sum().backward()
    assert tensor.grad is not None and tensor.grad.abs().sum() > 0


CLI_DIR = Path(os.environ.get("CRIPSER_CLI_DIR", Path(__file__).parent.parent / "build"))
PROGRAMS = {"V": CLI_DIR / "cubicalripser", "T": CLI_DIR / "tcubicalripser"}


@pytest.mark.skipif(
    not all(p.exists() for p in PROGRAMS.values()),
    reason=f"CLI programs not found in {CLI_DIR}",
)
@pytest.mark.parametrize("filtration", FILTRATIONS)
@pytest.mark.parametrize("shape", [(12,), (7, 8), (5, 4, 6), (3, 4, 3, 3)])
@pytest.mark.parametrize("options", [[], ["--top_dim"], ["--embedded"]])
def test_cli_periodic_matches_python(tmp_path, filtration, shape, options):
    arr = datasets.uniform_noise(shape, levels=5, seed=12)
    src = tmp_path / "input.npy"
    out = tmp_path / "output.csv"
    np.save(src, arr)
    subprocess.run(
        [str(PROGRAMS[filtration]), "--periodic", *options, "--maxdim", "4",
         "--output", str(out), str(src)],
        check=True,
        capture_output=True,
    )
    table = np.loadtxt(out, delimiter=",", ndmin=2)
    fn = cripser.computePH if filtration == "V" else cripser.computePH_T
    expected = fn(arr, maxdim=4, periodic=True, top_dim="--top_dim" in options,
                  embedded="--embedded" in options)
    np.testing.assert_array_equal(table, expected)
