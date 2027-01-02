# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
from io import BytesIO
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("gudhi")
pytest.importorskip("nibabel")
from demo.benchmarks import run_ct_replay as replay


def test_replay_rotates_scans_and_methods_and_excludes_warmup(monkeypatch):
    maps = torch.rand((6, 1, 5, 5, 5), generator=torch.Generator().manual_seed(431))
    maps[1].mul_(4).floor_().div_(4)  # Tied values can change the selected endpoints.
    targets = torch.tensor([[[1, 0, 0]]] * len(maps))
    measure = replay.spleen._measure
    calls, gradients, threads = [], {}, []

    def timed(fn, p, target):
        # Exercise the real loss and gradient with a deterministic clock.
        case = next(i for i, m in enumerate(maps) if torch.equal(p[0], m))
        method, visits = calls[-1]
        assert isinstance(fn, replay.spleen.GudhiTopologicalLoss) == (method == "gudhi")
        sweep = len(visits) // len(maps)
        visits.append(case)
        _, extra, loss, grad = measure(fn, p, target)
        gradients[method, case] = grad
        ms = (1000, 1, 4, 2)[sweep] + case
        return ms * (3 if method == "gudhi" else 1), extra, loss, grad

    def in_process(cmd, *, input, cwd):
        calls.append((cmd[-3], []))
        output = BytesIO()
        with monkeypatch.context() as patch:
            patch.setattr(replay, "sys", SimpleNamespace(
                argv=cmd[4:], stdin=SimpleNamespace(buffer=BytesIO(input)), stdout=SimpleNamespace(buffer=output)))
            replay.main()
        return output.getvalue()

    monkeypatch.setattr(replay.spleen, "_measure", timed)
    monkeypatch.setattr(replay, "subprocess", SimpleNamespace(check_output=in_process))
    monkeypatch.setattr(torch, "set_num_threads", threads.append)
    result = replay.replay(maps, targets, torch.device("cpu"), 2)
    assert threads == [1] * 4
    assert [method for method, _ in calls] == ["cripser_one", "gudhi", "gudhi", "cripser_one"]
    for j, (_, visits) in enumerate(calls):
        starts = range(3 * (j // 2) - 1, 3 * (j // 2) + 3)
        assert visits == [(first + i) % 6 for first in starts for i in range(6)]
    assert result["median_ms"] == {"cripser_one": 4.5, "gudhi": 13.5}
    assert result["ratio_of_medians"] == 3
    assert result["max_loss_abs_diff"] < 1e-6
    diff = [(gradients["cripser_one", i] - gradients["gudhi", i]).abs() for i in range(6)]
    for run in result["runs"]:
        assert run["methods"]["cripser_one"]["case_median_ms"] == [2, 3, 4, 5, 6, 7]
        assert run["gradient_max_abs_diff"] == [d.max().item() for d in diff]
        assert run["gradient_voxels_diff_gt_1e-6"] == [int((d > 1e-6).sum()) for d in diff]
