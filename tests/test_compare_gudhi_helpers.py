from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def detailed(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from demo.compare import detailed

    return detailed


def test_resolve_dataset_path_prefers_sample_stem(detailed):
    repo_root = Path(__file__).resolve().parent.parent
    sample_dir = repo_root / "sample"

    resolved = detailed._resolve_dataset_path("bonsai128", sample_dir)

    assert resolved == (sample_dir / "bonsai128.npy").resolve()


def test_collect_sample_dataset_paths_expands_directory(tmp_path, detailed):
    repo_root = tmp_path / "repo"
    sample_dir = repo_root / "sample"
    nested_dir = sample_dir / "nested"
    nested_dir.mkdir(parents=True)
    np.save(sample_dir / "alpha.npy", np.arange(4, dtype=np.uint8))
    np.save(nested_dir / "beta.npy", np.arange(6, dtype=np.uint8))

    rows = detailed._collect_sample_dataset_paths(["sample"], sample_dir, repo_root)

    assert [(name, path.relative_to(repo_root).as_posix()) for name, path in rows] == [
        ("alpha", "sample/alpha.npy"),
        ("sample/nested/beta", "sample/nested/beta.npy"),
    ]


def test_collect_sample_dataset_paths_creates_fetchable_volume(tmp_path, monkeypatch, detailed):
    from cripser import datasets

    volume = np.arange(4 * 6 * 8, dtype=np.float64).reshape(4, 6, 8)
    fetched = []
    monkeypatch.setattr(datasets, "fetch", lambda name: fetched.append(name) or volume)
    repo_root = tmp_path / "repo"
    sample_dir = repo_root / "sample"

    rows = detailed._collect_sample_dataset_paths(
        ["bonsai128", "sample/bonsai256.npy", "fuel"], sample_dir, repo_root
    )

    assert [name for name, _ in rows] == ["bonsai128", "bonsai256", "fuel"]
    assert fetched == ["bonsai", "bonsai", "fuel"]
    assert np.array_equal(np.load(sample_dir / "bonsai128.npy"), volume[::2, ::2, ::2])
    assert np.array_equal(np.load(sample_dir / "bonsai256.npy"), volume)
    assert np.array_equal(np.load(sample_dir / "fuel.npy"), volume)


def test_collect_sample_dataset_paths_missing_unknown(tmp_path, detailed):
    repo_root = tmp_path / "repo"
    sample_dir = repo_root / "sample"
    with pytest.raises(FileNotFoundError):
        detailed._collect_sample_dataset_paths(["unknown"], sample_dir, repo_root)


def test_interrupted_sample_write_can_be_retried(tmp_path, monkeypatch, detailed):
    from cripser import datasets

    sample_dir = tmp_path / "sample"
    arr = np.zeros((4, 4, 4))
    monkeypatch.setattr(datasets, "fetch", lambda name: arr)

    def interrupted_save(handle, values):
        handle.write(b"partial")
        assert not list(sample_dir.rglob("*.npy"))
        raise OSError("write interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(np, "save", interrupted_save)
        with pytest.raises(OSError, match="write interrupted"):
            detailed._collect_sample_dataset_paths(["bonsai128"], sample_dir, tmp_path)

    rows = detailed._collect_sample_dataset_paths(["bonsai128"], sample_dir, tmp_path)
    np.testing.assert_array_equal(np.load(rows[0][1]), arr[::2, ::2, ::2])
