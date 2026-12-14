import ast
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def driver(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    return importlib.import_module("demo.compare.batch")


def test_canonical_barcode_preserves_multiplicity_and_essential_bars(driver):
    pairs = [[1, 3, np.inf], [0, 7, 7], [0, 2, 255], [1, 1, 4],
             [0, 2, 255], [1, 3, np.finfo(np.float64).max]]
    expected = [[0, 2, 255], [0, 2, 255], [1, 1, 4], [1, 3, np.inf], [1, 3, np.inf]]
    np.testing.assert_array_equal(driver.canonical_barcode(pairs, 2), expected)
    assert driver.canonical_barcode(np.empty((0, 3)), 2).shape == (0, 3)


@pytest.mark.parametrize("row", [
    [0, 1], [-1, 0, 1], [2, 0, 1], [0.5, 0, 1], [0, 2, 1],
    [0, np.nan, 1], [0, 0, -np.inf], [0, 0, 256], [0, 1.5, np.inf],
])
def test_canonical_barcode_rejects_malformed_rows(driver, row):
    with pytest.raises(ValueError):
        driver.canonical_barcode([row], 2)


def emitting_program(work, rows):
    # Exercise the timed subprocess and output reader without a vendor installation.
    text = "\n".join(" ".join(map(str, row)) for row in rows)
    command = [sys.executable, "-I", "-S", "-c", f"print({text!r})"]
    return command, lambda: np.loadtxt(work / "stdout.txt", ndmin=2)


def print_in_process(command, work):
    # What an emitting_program command prints, without starting a process.
    (work / "stdout.txt").write_text(ast.literal_eval(command[-1][len("print("):-1]) + "\n")
    return 1.0, None


def test_gudhi_selector_runs_both_constructions_once(driver, monkeypatch, tmp_path):
    from demo.compare.__main__ import main

    selected = []

    def capture_selection(args, name, image):
        selected.extend(args.tools)
        return [], False, len(args.tools)

    image, report = tmp_path / "image.npy", tmp_path / "report.md"
    np.save(image, np.zeros((2, 3), dtype=np.uint8))
    monkeypatch.setattr(driver, "compare_dataset", capture_selection)
    monkeypatch.setattr(driver.metadata, "version", lambda name: "3.13.0")
    assert main(["software", "--tools", "gudhi", "gudhi-v", "perseus",
                 "--input", str(image), "--report", str(report)]) == 0
    assert selected == ["gudhi-v", "gudhi-t", "perseus"]
    assert report.read_text(encoding="utf-8").count("| GUDHI | 3.13.0 |") == 1


def test_batch_inputs_fetch_missing_bonsai_and_reuse_existing_samples(driver, monkeypatch, tmp_path):
    from cripser import datasets
    from demo.compare.__main__ import main

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(driver, "ROOT", tmp_path)
    volume = np.arange(4 * 6 * 8, dtype=np.float64).reshape(4, 6, 8)
    fetched = []
    monkeypatch.setattr(datasets, "fetch", lambda name: fetched.append(name) or volume)
    images = []

    def compare(args, name, image):
        images.append(image)
        return [], False, 1

    monkeypatch.setattr(driver, "compare_dataset", compare)
    args = ["software", "--tools", "gudhi", "--report", "report.md"]
    for name, expected in [("bonsai128", volume[::2, ::2, ::2]), ("bonsai256", volume)]:
        path = Path("sample") / f"{name}.npy"
        for _ in range(2):
            assert main([*args, "--input", str(path)]) == 0
            np.testing.assert_array_equal(images[-1], expected)
        np.testing.assert_array_equal(np.load(path), expected)
    assert main([*args, "--input", "elsewhere/bonsai128.npy", "--input", "sample/unknown.npy"]) == 1
    assert Path("report.md").read_text(encoding="utf-8").count("Input ERROR") == 2
    assert fetched == ["bonsai", "bonsai"]


@pytest.mark.parametrize(("key", "warmup"), [("cubicle", 0), ("cubicle", 1), ("cubicle", 2), ("homccube", 1)])
def test_only_cubicle_reuses_its_warmup_signature_file(driver, monkeypatch, key, warmup):
    starts = []

    def prepare(software, work, image):
        starts.append({p.name: p.read_bytes() for p in work.iterdir()})
        return ["vendor"], lambda: np.loadtxt(work / "pairs.txt", ndmin=2)

    def reference(cli_dir, construction, work, image):
        return ["reference"], lambda: np.loadtxt(work / "pairs.txt", ndmin=2)

    def run_process(command, work):
        (work / "pairs.txt").write_text("0 0 1\n")
        if command == ["vendor"]:
            (work / "configs_3.txt").write_bytes(str(len(starts)).encode())
            (work / "scratch").touch()
        return 1.0, 1.0

    monkeypatch.setattr(driver, "prepare_reference", reference)
    monkeypatch.setattr(driver, "run_process", run_process)
    monkeypatch.setitem(driver.TOOLS, key, (*driver.TOOLS[key][:-1], prepare))
    args = SimpleNamespace(tools=[key], cli_dir=None, software_dir=None, runs=2, warmup=warmup)
    for seed in [0, 1]:
        image = np.random.default_rng(seed).integers(256, size=(4, 5), dtype=np.uint8)
        offset = len(starts)
        _, failed, compared = driver.compare_dataset(args, "example", image)
        assert not failed and compared == 1
        cached = {"configs_3.txt": str(offset + 1).encode()} if key == "cubicle" and warmup else {}
        assert starts[offset:] == [{}] + [cached] * (warmup + args.runs - 1)


@pytest.mark.parametrize(("omit", "strict", "status"), [
    (None, False, 0), (None, True, 1), ("duplicate", False, 1),
    ("essential", False, 1), ("all_tools", False, 1),
])
def test_report_matches_each_construction_and_returns_failure(
    driver, monkeypatch, tmp_path, omit, strict, status
):
    image = np.array([[0, 1, 0, 2, 0], [1, 0, 1, 2, 1]], dtype=np.uint8)
    input_file, report = tmp_path / "diagonal.npy", tmp_path / "report.md"
    np.save(input_file, image)
    v = [(0, 0, 1), (0, 0, 1), (0, 0, 2), (0, 0, np.inf)]
    t = [(0, 0, 2), (0, 0, np.inf)]

    def reference(cli_dir, construction, work, values):
        np.testing.assert_array_equal(values, image)
        return emitting_program(work, v if construction == "V" else t)

    def dipha(software, work, values):
        rows = {"duplicate": v[1:], "essential": v[:-1]}.get(omit, v)
        return emitting_program(work, rows)

    def cubicle(software, work, values):
        return emitting_program(work, t[:1])  # Cubicle omits the essential class.

    def missing(software, work, values):
        raise FileNotFoundError("test executable is unavailable")

    monkeypatch.setattr(driver, "prepare_reference", reference)
    for key, prepare in [("dipha", dipha), ("cubicle", cubicle), ("homccube", missing)]:
        monkeypatch.setitem(driver.TOOLS, key, (*driver.TOOLS[key][:-1], prepare))
    tools = ["homccube"] if omit == "all_tools" else ["dipha", "cubicle", "homccube"]
    argv = ["software", "--software-dir", str(tmp_path), "--input", str(input_file),
            "--report", str(report), "--tools", *tools,
            "--runs", "1", "--warmup", "0"]
    if strict:
        argv.append("--require-all")
    if (omit, strict) != (None, False):  # one case runs the child processes
        monkeypatch.setattr(driver, "run_process", print_in_process)
    from demo.compare.__main__ import main
    assert main(argv) == status
    result = report.read_text(encoding="utf-8")
    assert "| HomCCube | V | SKIP |" in result and "test executable is unavailable" in result
    if omit == "all_tools":
        assert "No external barcode was compared." in result
        return
    assert "| Cubicle | T | MATCH |" in result
    if omit is None:
        assert "| DIPHA | V | MATCH |" in result
    else:
        assert "| DIPHA | V | MISMATCH |" in result and "1 missing" in result
