# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""Check the inputs to the published comparisons without running the experiments."""

import json
from pathlib import Path

import numpy as np
import pytest

from cripser import datasets
from demo.benchmarks import run_core_benchmarks as core


def test_bonsai_cache_requires_the_correct_crop(tmp_path, monkeypatch):
    monkeypatch.setattr(datasets, "fetch", lambda name: pytest.fail("Unexpected download"))
    path = tmp_path / "bonsai128.npy"
    for side, error in [(2, "shape"), (128, "Unexpected values")]:
        np.save(path, np.zeros((side,) * 3, dtype=np.uint8))
        with pytest.raises(ValueError, match=error):
            core.ensure_bonsai_samples(tmp_path)


def test_figure_inputs_require_complete_comparisons():
    mpl = pytest.importorskip("matplotlib")
    with mpl.rc_context():
        from demo.benchmarks import make_figures as figures

    shape = [256] * 3
    methods = {k: {"peak_rss_mib": 1} for k in ("0", "1", "flash", "gudhi_cc", "gudhi_sk")}
    v = dict(dataset="bonsai256", shape=shape, construction="V", methods=methods,
             input_sha256=core.BONSAI_SHA256[256])
    t = dict(v, construction="T")
    settings = dict(runs=0, warmup=0, seed=107)
    figures._check_core(dict(settings=settings, head_to_head=[v, t]), {"bonsai256": shape}, 0)
    for other, error in [(v, "one V and one T"), (dict(t, shape=[128] * 3), "shape"),
                         (dict(t, input_sha256=core.BONSAI_SHA256[128]), "digest")]:
        with pytest.raises(ValueError, match=error):
            figures._check_core(dict(settings=settings, head_to_head=[v, other]), {"bonsai256": shape}, 0)

    times = {"cripser": [1.] * 6, "torch_topological": [2.] * 6}
    cases = [dict(shape=s, elapsed_ms=times) for s in ([64, 64], [32, 32, 32])]
    layer = dict(cases=cases, paired_runs=6, filtration="T", coeff=11, dtype="float64")
    figures._check_layer(layer)  # Complete results may predate the quick flag.
    for change in (dict(quick=True), dict(cases=[dict(shape=[16, 16]), dict(shape=[8] * 3)]),
                   dict(paired_runs=1), dict(cases=cases[:1])):
        with pytest.raises(ValueError, match="layer"):
            figures._check_layer({**layer, **change})
    times["cripser"].pop()
    with pytest.raises(ValueError, match="six paired"):
        figures._check_layer(layer)


def test_replay_requires_the_same_predictions_and_balanced_order():
    mpl = pytest.importorskip("matplotlib")
    with mpl.rc_context():
        from demo.benchmarks import make_figures as figures

    hashes = [str(i) for i in range(6)]
    selected = dict(epoch=25, cases=[{"prediction_sha256": h} for h in hashes])
    common = dict(system=dict(cripser="x", source_digest="y", device="cpu"),
                  archive_sha256="z", seed=107, shape=[48] * 3)
    ct = dict(common, checkpoints={"validation_best": selected})
    keys = ["cripser_one", "gudhi"]
    runs = []
    for i in range(4):
        methods = {k: dict(timings_ms=[[1, 3, 2 + j]] * 6, peak_rss_mib=200)
                   for j, k in enumerate(keys)}
        runs.append(dict(order=keys[::-1] if i % 2 else keys, methods=methods))
    replay = dict(common, prediction_sha256=hashes, checkpoint="validation_best", epoch=25,
                  runs=runs, repeats=4, paired_runs=3, warmup=1, maps_per_call=1,
                  torch_num_threads=1, cripser_n_threads=1)
    estimates = figures._replay_estimates(ct, replay)
    assert estimates["ReplayLow"] == estimates["ReplayHigh"] == "1.50"
    for change in (dict(prediction_sha256=hashes[::-1]), dict(epoch=24), dict(torch_num_threads=2),
                   dict(runs=runs[::-1]), dict(runs=runs[:2])):
        with pytest.raises(ValueError):
            figures._replay_estimates(ct, {**replay, **change})


def test_recorded_training_protocol():
    directory = Path(core.__file__).parent / "results"
    if not directory.exists():
        pytest.skip("Benchmark records are distributed with the repository")
    mpl = pytest.importorskip("matplotlib")
    with mpl.rc_context():
        from demo.benchmarks import make_figures as figures

    names = ("core", "large", "step", "spleen", "segmentation", "layer")
    data = [json.loads((directory / (n + ".json")).read_text(encoding="utf-8")) for n in names]
    figures._check_results(*data)
    ct, seg = data[3:5]
    other = json.loads((directory / "segmentation-default.json").read_text(encoding="utf-8"))
    figures._check_results(*data[:4], other, data[5])
    for key in ("segmentation_2d", "segmentation_3d"):
        assert seg[key]["protocol"]["cudnn_deterministic"]
        assert seg[key]["splits"] == other[key]["splits"]
    for record, key, value in (
        (ct["checkpoints"], "extra", ct["checkpoints"]["initial"]),
        (ct, "targets_verified", False),
        (seg["segmentation_2d"]["protocol"], "warmup_epochs", 1),
        (seg["segmentation_3d"]["splits"][0]["test"], "unique_masks", 6),
    ):
        with pytest.MonkeyPatch.context() as patch:
            patch.setitem(record, key, value)
            with pytest.raises(ValueError):
                figures._check_results(*data)
