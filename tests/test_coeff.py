"""Coefficients in F_p (``coeff``).

Over F_p, H_1 of 3D input and H_1, H_2 of 4D input can differ from F_2: a
loop that is q times a generator dies when that generator enters over F_p
exactly when p divides q.  On the 3-torus the top dimension can differ too.
Everything else is the same for every p.
"""

import os

import numpy as np
import pytest

import cripser
from cripser import datasets


def _noise(shape, seed):
    return np.random.default_rng(seed).random(shape)


# Inputs whose H_1 over F_2 differs from that over F_3 (found with GUDHI).
DIFFERING = [((20, 20, 20), 22, "T"), ((24, 24, 24), 8, "V")]
# 4D input whose H_1 and H_2 over F_2 differ from those over F_3.
DIFFERING_4D = ((12, 12, 12, 12), 11, "T")

# Inputs on which the computation from critical cells (the default) is
# compared with the reduction of every cell: two that depend on p, and two
# with many equal values, where the tie rules matter.
CRITICAL = {
    "3d": lambda: _noise(*DIFFERING[0][:2]),
    "4d": lambda: _noise(*DIFFERING_4D[:2]),
    "levels": lambda: datasets.uniform_noise((34, 36, 35), levels=4, seed=4),
    "levels4d": lambda: datasets.uniform_noise((13, 14, 16, 15), levels=3, seed=9),
}


def _six_connected(points):
    """The voxel path through the points, one axis step at a time."""
    path = [tuple(points[0])]
    for target in points[1:]:
        cur = list(path[-1])
        for a in range(len(cur)):
            while cur[a] != target[a]:
                cur[a] += 1 if target[a] > cur[a] else -1
                path.append(tuple(cur))
    return path


def _cable(q, n=32, radius=9.0, tube=4.0):
    """A closed curve (value 0) winding q times along a solid torus (value 1),
    in a cube of value 2.  In the solid torus the curve is q times the
    generator, so over F_p its H_1 class dies at 1, where the generator is
    born, exactly when p divides q; otherwise it lives until 2."""
    t = np.linspace(0.0, 2 * np.pi, 8000, endpoint=False)
    c = n / 2
    ring = radius + tube * np.cos(t)
    points = np.rint(np.stack(
        [ring * np.cos(q * t) + c, ring * np.sin(q * t) + c, tube * np.sin(t) + c], axis=1,
    )).astype(int)
    arr = np.full((n, n, n), 2.0)
    g = np.indices(arr.shape) - c
    arr[np.hypot(np.hypot(g[0], g[1]) - radius, g[2]) <= tube + 2] = 1.0
    for v in _six_connected(np.vstack([points, points[:1]])):
        arr[v] = 0.0
    return arr


def _double_winding_tube(n=16):
    """On the 3-torus, value 1 on a closed curve that winds twice around axis
    0 (and once around a circle across it), 0 elsewhere.  Over F_2 the
    complement of the curve has three classes in H_2, which the torus has, and
    a class in H_1 that dies at 1; over F_3 one of the three H_2 classes is
    born at 1 instead."""
    t = np.linspace(0.0, 1.0, 4000, endpoint=False)
    points = np.rint(np.stack(
        [2 * n * t, n / 2 + n / 4 * np.cos(2 * np.pi * t), n / 2 + n / 4 * np.sin(2 * np.pi * t)],
        axis=1,
    )).astype(int)
    arr = np.zeros((n, n, n))
    for x, y, z in _six_connected(np.vstack([points, points[:1] + [2 * n, 0, 0]])):
        arr[x % n, y, z] = 1.0
    return arr


def _bars(ph, dim):
    return sorted(map(tuple, ph[ph[:, 0] == dim][:, 1:3].tolist()))


@pytest.mark.parametrize("filtration", ["V", "T"])
@pytest.mark.parametrize("ndim", [3, 4])
@pytest.mark.parametrize("q", [2, 3])
@pytest.mark.parametrize("p", [2, 3, 5])
def test_cable_splits_when_p_divides_the_winding(filtration, ndim, q, p):
    arr = _cable(q)
    if ndim == 4:  # the same complex times an interval
        arr = np.repeat(arr[..., None], 2, axis=3)
    ph = cripser.compute_ph(arr, filtration=filtration, maxdim=ndim - 1, coeff=p)
    expected = [(0.0, 1.0), (1.0, 2.0)] if q % p == 0 else [(0.0, 2.0)]
    assert _bars(ph, 1) == expected
    assert all(_bars(ph, d) == [] for d in range(2, ndim))


@pytest.mark.parametrize("shape,seed,filtration",
                         DIFFERING + [DIFFERING_4D, ((8, 8, 8, 8), 0, "V"), ((8, 8, 8, 8), 0, "T")])
@pytest.mark.parametrize("p", [3, 5])
def test_matches_gudhi(shape, seed, filtration, p):
    gd = pytest.importorskip("gudhi")
    arr = _noise(shape, seed)
    ph = cripser.compute_ph(arr, filtration=filtration, maxdim=arr.ndim - 1, coeff=p)
    kw = {"vertices": arr} if filtration == "V" else {"top_dimensional_cells": arr}
    cc = gd.CubicalComplex(**kw)
    cc.persistence(homology_coeff_field=p, min_persistence=0)
    for d in range(arr.ndim):
        expected = sorted(map(tuple, cc.persistence_intervals_in_dimension(d).tolist()))
        assert _bars(ph, d) == expected, f"H{d}"


@pytest.mark.parametrize("shape,seed,filtration", DIFFERING)
def test_only_h1_depends_on_p_in_3d(shape, seed, filtration):
    arr = _noise(shape, seed)
    f2 = cripser.compute_ph(arr, filtration=filtration, maxdim=2)
    f3 = cripser.compute_ph(arr, filtration=filtration, maxdim=2, coeff=3)
    assert _bars(f2, 1) != _bars(f3, 1)
    for d in (0, 2):  # with the same locations and order
        np.testing.assert_array_equal(f2[f2[:, 0] == d], f3[f3[:, 0] == d])
    top2 = cripser.compute_ph(arr, filtration=filtration, top_dim=True)
    top3 = cripser.compute_ph(arr, filtration=filtration, top_dim=True, coeff=3)
    np.testing.assert_array_equal(top2, top3)
    np.testing.assert_array_equal(_bars(top3, 2), _bars(f3, 2))


def test_h1_and_h2_depend_on_p_in_4d():
    shape, seed, filtration = DIFFERING_4D
    arr = _noise(shape, seed)
    f2 = cripser.compute_ph(arr, filtration=filtration)
    f3 = cripser.compute_ph(arr, filtration=filtration, coeff=3)
    for d in (1, 2):
        assert _bars(f2, d) != _bars(f3, d), f"H{d}"
    for d in (0, 3):
        np.testing.assert_array_equal(f2[f2[:, 0] == d], f3[f3[:, 0] == d])

# CRIPSER_CRITICAL would send both sides of these comparisons the same way
# (as in test_critical_cells.py).
compares_computations = pytest.mark.skipif(
    "CRIPSER_CRITICAL" in os.environ,
    reason="CRIPSER_CRITICAL overrides the choice of computation",
)


@compares_computations
@pytest.mark.parametrize("filtration", ["V", "T"])
@pytest.mark.parametrize("name", sorted(CRITICAL))
def test_critical_cells_match_every_cell(filtration, name):
    # On any number of threads, byte for byte.  The stored columns keep their
    # coefficients in 1, 2 or 4 bytes as p needs: 257 and 65537 are the
    # smallest primes that need 2 and 4.
    arr = CRITICAL[name]()
    for p in (3, 257, 65537, 2**31 - 1):
        expected = cripser.compute_ph(arr, filtration=filtration, coeff=p, critical=False,
                                      inf_cutoff=False)
        for n_threads in (1, 3, 0):
            actual = cripser.compute_ph(arr, filtration=filtration, coeff=p, n_threads=n_threads,
                                        inf_cutoff=False)
            assert actual.tobytes() == expected.tobytes(), f"p={p}, n_threads={n_threads}"


# The budget is read once per process, so this runs the CLI.
@compares_computations
@pytest.mark.parametrize("filtration", ["V", "T"])
@pytest.mark.parametrize("name", ["3d", "4d"])
@pytest.mark.parametrize("p", ["3", "257", "65537"])
def test_critical_cells_with_columns_cut_short(run_cli, monkeypatch, filtration, name, p):
    # A small budget leaves columns with rows, and their coefficients, that
    # the reduction has to look at itself; their address follows the
    # coefficients of the rows before, 1, 2 or 4 bytes each.
    arr = CRITICAL[name]()
    expected = run_cli(arr, filtration, "--coeff", p, "--no-critical")
    for budget in ("0", "2"):
        monkeypatch.setenv("CRIPSER_EXPAND", budget)
        for threads in ("1", "0"):
            actual = run_cli(arr, filtration, "--coeff", p, "--critical", "--threads", threads)
            np.testing.assert_array_equal(actual, expected,
                                          err_msg=f"budget {budget}, --threads {threads}")


@pytest.mark.parametrize("filtration", ["V", "T"])
@pytest.mark.parametrize("shape", [(60,), (24, 24)])
@pytest.mark.parametrize("periodic", [False, True])
def test_1d_and_2d_do_not_depend_on_p(filtration, shape, periodic):
    arr = _noise(shape, 1)
    for top_dim in (False, True):
        expected = cripser.compute_ph(arr, filtration=filtration, periodic=periodic, top_dim=top_dim)
        actual = cripser.compute_ph(arr, filtration=filtration, periodic=periodic, top_dim=top_dim, coeff=7)
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("filtration", ["V", "T"])
def test_3_torus(filtration):
    arr = _double_winding_tube()
    inf = float("inf")
    expected_h2 = {2: [(0.0, inf)] * 3, 3: [(0.0, inf), (0.0, inf), (1.0, inf)]}
    for p in (2, 3):
        full = cripser.compute_ph(arr, filtration=filtration, maxdim=3, periodic=True, coeff=p)
        top = cripser.compute_ph(arr, filtration=filtration, periodic=True, top_dim=True, coeff=p)
        assert _bars(full, 2) == expected_h2[p]
        assert _bars(top, 2) == expected_h2[p]
        assert ((0.0, 1.0) in _bars(full, 1)) == (p == 2)


@pytest.mark.parametrize("filtration", ["V", "T"])
def test_3_torus_matches_gudhi(filtration):
    gd = pytest.importorskip("gudhi")
    arr = _double_winding_tube()
    for p in (2, 3):
        ph = cripser.compute_ph(arr, filtration=filtration, maxdim=3, periodic=True, coeff=p)
        kw = {"vertices": arr} if filtration == "V" else {"top_dimensional_cells": arr}
        cc = gd.PeriodicCubicalComplex(**kw, periodic_dimensions=[True] * 3)
        cc.persistence(homology_coeff_field=p, min_persistence=0)
        for d in range(4):
            expected = sorted(map(tuple, cc.persistence_intervals_in_dimension(d).tolist()))
            assert _bars(ph, d) == expected, f"F_{p} H{d}"



@pytest.mark.parametrize("filtration", ["V", "T"])
def test_4_torus(filtration):
    # The 3-torus example times a periodic axis of length 2: by the Kunneth
    # formula, its H_1 and H_2 appear again one dimension up, so H_2 and H_3
    # depend on p.  The top dimension of the 4-torus is computed in full.
    gd = pytest.importorskip("gudhi")
    tube = _double_winding_tube()
    arr = np.stack([tube, tube], axis=3)
    ph = {}
    for p in (2, 3):
        ph[p] = cripser.compute_ph(arr, filtration=filtration, maxdim=4, periodic=True, coeff=p)
        kw = {"vertices": arr} if filtration == "V" else {"top_dimensional_cells": arr}
        cc = gd.PeriodicCubicalComplex(**kw, periodic_dimensions=[True] * 4)
        cc.persistence(homology_coeff_field=p, min_persistence=0)
        for d in range(5):
            expected = sorted(map(tuple, cc.persistence_intervals_in_dimension(d).tolist()))
            assert _bars(ph[p], d) == expected, f"F_{p} H{d}"
        top = cripser.compute_ph(arr, filtration=filtration, periodic=True, top_dim=True, coeff=p)
        assert _bars(top, 3) == _bars(ph[p], 3)
    for d in (2, 3):
        assert _bars(ph[2], d) != _bars(ph[3], d)


def test_embedded_and_threshold_over_f_p():
    shape, seed, filtration = DIFFERING[0]
    arr = _noise(shape, seed)
    other = "V" if filtration == "T" else "T"
    plain = cripser.compute_ph(arr, filtration=filtration, maxdim=2, coeff=3)
    assert _bars(plain, 1) != _bars(cripser.compute_ph(arr, filtration=filtration, maxdim=2), 1)
    # Alexander duality holds over every field: the finite intervals of H_k
    # are those of H_(2-k) of the other construction, embedded, as
    # (-death, -birth).
    embedded = cripser.compute_ph(arr, filtration=other, embedded=True, maxdim=2, coeff=3)
    for k in range(3):
        finite = [b for b in _bars(plain, k) if b[1] < float("inf")]
        dual = sorted((-d, -b) for b, d in _bars(embedded, 2 - k) if abs(b) < 1e300 and d < float("inf"))
        np.testing.assert_allclose(np.array(dual), np.array(finite))
    # Below a threshold t, the intervals are those born below t, cut at t.
    t = 0.5
    cut = cripser.compute_ph(arr, filtration=filtration, maxdim=2, coeff=3, threshold=t)
    for k in range(3):
        expected = [(b, min(d, t)) for b, d in _bars(plain, k) if b < t and b != min(d, t)]
        assert _bars(cut, k) == sorted(expected)

def test_large_prime():
    shape, seed, filtration = DIFFERING[1]
    arr = _noise(shape, seed)
    small = cripser.compute_ph(arr, filtration=filtration, maxdim=2, coeff=46337)
    large = cripser.compute_ph(arr, filtration=filtration, maxdim=2, coeff=2**31 - 1)
    np.testing.assert_array_equal(large, small)


@pytest.mark.parametrize("coeff", [0, 1, 4, 9, -3, 2**31])
def test_rejects_coeff_that_is_not_a_prime_below_2_31(coeff):
    with pytest.raises(ValueError, match="prime below 2\\^31"):
        cripser.compute_ph(np.zeros((3, 3, 3)), coeff=coeff)


def test_rejects_representatives_over_f_p():
    with pytest.raises(ValueError, match="coeff=2"):
        cripser.compute_ph(np.zeros((3, 3, 3)), coeff=3, representatives=True)


@pytest.mark.parametrize("filtration", ["V", "T"])
def test_cli(run_cli, run_cli_process, filtration):
    shape, seed, _ = DIFFERING[0]
    arr = _noise(shape, seed)
    compute = cripser.computePH if filtration == "V" else cripser.computePH_T
    expected = compute(arr, maxdim=2, coeff=3)
    np.testing.assert_array_equal(run_cli(arr, filtration, "--coeff", "3"), expected)
    # In the reduction of every cell, columns that are not cached are added as
    # their coboundaries alone.
    np.testing.assert_array_equal(run_cli(arr, filtration, "--coeff", "3", "--no-critical",
                                          "--min_recursion_to_cache", "1000000"), expected)
    np.testing.assert_array_equal(
        run_cli(arr, filtration, "--coeff", "3", "--no-critical", "--cache_size", "3"), expected)
    result = run_cli_process(arr, filtration, "--coeff", "4")
    assert result.returncode == 1
    assert "prime below 2^31" in result.stderr


def test_torch():
    torch = pytest.importorskip("torch")
    shape, seed, filtration = DIFFERING[0]
    arr = _noise(shape, seed)
    expected = cripser.compute_ph(arr, filtration=filtration, maxdim=2, coeff=3)
    actual = cripser.compute_ph_torch(torch.from_numpy(arr), filtration=filtration, maxdim=2, coeff=3)
    np.testing.assert_array_equal(actual.numpy(), expected)
    # As compute_ph, it takes no float: 3.7 is not read as 3.
    with pytest.raises(TypeError):
        cripser.compute_ph_torch(torch.from_numpy(arr), coeff=3.7)
