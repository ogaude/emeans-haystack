# SPDX-FileCopyrightText: 2026-present ogaude <ogaude.code@proton.me>
#
# SPDX-License-Identifier: Apache-2.0

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pytest

import run_grid
from methods import SETTINGS
from run_grid import DEFAULTS_SIZES, Cell, defaults_grid, full_grid, labels_path, run


class FakeRunner:
    def __init__(self) -> None:
        self.probes: list[Cell] = []
        self.trains: list[tuple[Cell, bool]] = []
        self.scores: list[Cell] = []

    def probe(self, cell: Cell) -> float:
        self.probes.append(cell)
        return 1.0

    def train(self, cell: Cell, *, warm: bool) -> dict[str, Any]:
        self.trains.append((cell, warm))
        setting = cell.setting
        return {
            "cold_s": 0.5,
            "warm_s": 0.25 if warm else None,
            "warm_status": "measured" if warm else "skipped (cost)",
            "transfer_s": None,
            "backend": "fake",
            "precision": "fp32",
            "passes_used": 20.0,
            "centroids_path": "/nonexistent/c.npy",
            "info": {
                "init": "k-means++" if setting else "given",
                "n_train": cell.n,
                "unused_threshold": 0.1,
                "train_seconds_cold": 0.4,
                "train_seconds_warm": 0.2,
                "assign_seconds_cold": 0.05,
                "assign_seconds_warm": 0.04,
            },
            "versions": {},
            "host": {},
            "data_info": {"data_id": "random-normal"},
        }

    def score(self, cell: Cell, _path: str) -> dict[str, Any]:
        self.scores.append(cell)
        return {"objective": 1.5, "objective_sum": 1.5 * cell.n, "n": cell.n, "k": cell.k}


def _run(cells: list[Cell], tmp_path: Path, runner: FakeRunner) -> list[dict]:
    results = tmp_path / "r.jsonl"
    run(cells, results=results, scratch=tmp_path / "s", cap_s=3600.0, runner=runner, clock=lambda: "t")
    return [json.loads(line) for line in results.read_text().splitlines()]


def test_defaults_grid_shape() -> None:
    cells = defaults_grid(["emeans-cpu"], ["random", "cohere"])
    assert len(cells) == 4 * 2 * 10 * 4 == 320
    assert all(c.n * c.k <= 1e7 for c in cells)
    assert {(c.n, c.k) for c in cells} == set(DEFAULTS_SIZES)
    assert {c.kind for c in cells} == {"defaults"}
    assert {c.seed for c in cells} == set(range(10))
    assert {c.setting for c in cells} == set(SETTINGS)
    assert len({c.key for c in cells}) == 320


def test_lloyd_methods_give_no_cell() -> None:
    cells = defaults_grid(["emeans-cpu", "faiss-lloyd", "sklearn-lloyd"], ["random"])
    assert {c.method for c in cells} == {"emeans-cpu"}
    assert defaults_grid(["faiss-lloyd"], ["random"]) == []


def test_passes_follow_the_setting() -> None:
    cells = defaults_grid(["emeans-cpu"], ["random"], seeds=(0,), sizes=((1_000, 32),))
    assert {c.setting: c.passes for c in cells} == {"haystack": 5.0, "p20-sample": 20.0, "p5-kpp": 5.0, "core": None}
    assert [c.setting for c in cells] == list(SETTINGS)


def test_existing_keys_unchanged_and_settings_distinct(tmp_path: Path) -> None:
    cell = Cell("emeans-cpu", "random", 100_000, 1024, 0, "main", None)
    assert cell.key == "emeans-cpu|random|100000|1024|euclidean|0|main|default"
    cells = defaults_grid(["emeans-cpu"], ["random"], seeds=(0,), sizes=((1_000, 32),))
    assert len({c.key for c in cells}) == 4
    assert len({labels_path(tmp_path, c) for c in cells}) == 4
    assert labels_path(tmp_path, cell) == tmp_path / "labels" / (cell.key.replace("|", "_") + ".npy")


def test_full_grid_unchanged() -> None:
    assert run_grid.NS == (100_000, 1_000_000)
    assert run_grid.KS == (1024, 4096, 16384, 65536)
    assert all(c.setting is None for c in full_grid(["emeans-cpu"], ["random"]))


def test_setting_cells_run_without_probe_or_cap(tmp_path: Path) -> None:
    runner = FakeRunner()
    cells = defaults_grid(["emeans-cpu"], ["random"], seeds=(0,), sizes=((1_000, 32),))
    records = _run(cells, tmp_path, runner)
    assert runner.probes == []
    assert [warm for _, warm in runner.trains] == [True] * 4
    assert not (tmp_path / "s" / "probes.jsonl").exists()
    assert len(records) == 8
    by_key = {r["key"]: r for r in records}
    cold = by_key[f"{cells[1].key}|cold"]
    assert cold["setting"] == "p20-sample"
    assert cold["init_requested"] == "sample"
    assert cold["init_used"] == "k-means++"
    assert cold["imports_timed"] is False
    assert cold["train_seconds"] == 0.4
    assert by_key[f"{cells[1].key}|warm"]["train_seconds"] == 0.2
    assert by_key[f"{cells[1].key}|warm"]["assign_seconds"] == 0.04
    assert cold["estimate_s"] is None


def test_existing_cells_record_imports_timed_and_given_init(tmp_path: Path) -> None:
    runner = FakeRunner()
    records = _run([Cell("emeans-cpu", "random", 10_000, 256, 0, "main", None)], tmp_path, runner)
    assert records[0]["setting"] is None
    assert records[0]["init_requested"] == "given"
    assert records[0]["imports_timed"] is True
    lloyd = _run([Cell("faiss-lloyd", "random", 10_000, 256, 0, "main", None)], tmp_path / "l", FakeRunner())
    assert lloyd[0]["init_requested"] is None
    assert lloyd[0]["imports_timed"] is True


@pytest.mark.parametrize(
    ("method", "kind", "setting", "wanted"),
    [
        ("emeans-cpu", "main", None, True),
        ("emeans-cpu", "defaults", "core", True),
        ("emeans-cpu", "sweep", None, False),
        ("faiss-lloyd", "main", None, False),
    ],
)
def test_labels_only_for_emeans_main_and_defaults(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, method: str, kind: str, setting: str | None, wanted: bool
) -> None:
    seen: list[list[str]] = []

    def fake_call(self: run_grid.SubprocessRunner, script: str, args: list[str]) -> dict[str, Any]:  # noqa: ARG001
        seen.append(args)
        return {}

    monkeypatch.setattr(run_grid.SubprocessRunner, "_call", fake_call)
    cell = Cell(method, "random", 1_000, 32, 0, kind, None, setting)
    runner = run_grid.SubprocessRunner(tmp_path, None)
    runner.score(cell, "c.npy")
    args = seen[0]
    assert ("--labels-out" in args) is wanted
    if wanted:
        assert args[args.index("--labels-out") + 1] == str(labels_path(tmp_path, cell))


def test_worker_args_use_setting_not_passes(tmp_path: Path) -> None:
    runner = run_grid.SubprocessRunner(tmp_path, None)
    cell = Cell("emeans-cpu", "random", 1_000, 32, 0, "defaults", 20.0, "p20-sample")
    args = runner._worker_args(cell, cell.passes, warm=True)
    assert args[args.index("--setting") + 1] == "p20-sample"
    assert "--passes" not in args
    plain = runner._worker_args(Cell("emeans-cpu", "random", 1_000, 32, 0, "sweep", 5.0), 5.0, warm=False)
    assert "--setting" not in plain
    assert plain[plain.index("--passes") + 1] == "5"


# --- start window, status, torn lines and the command line ---


def _cells() -> list[Cell]:
    return defaults_grid(["emeans-cpu"], ["random"], seeds=(0, 1), sizes=((1_000, 32),))


def test_closed_window_stops_before_a_cell(tmp_path: Path) -> None:
    runner = FakeRunner()
    cells = _cells()
    code = run(
        cells, results=tmp_path / "r.jsonl", scratch=tmp_path / "s", cap_s=None, runner=runner, may_start=lambda: False
    )
    assert code == run_grid.EXIT_WINDOW_CLOSED == 4
    assert runner.trains == []


def test_window_closing_mid_grid_and_resume(tmp_path: Path) -> None:
    cells = _cells()
    answers = iter([True, True, False])
    runner = FakeRunner()
    results = tmp_path / "r.jsonl"
    code = run(
        cells, results=results, scratch=tmp_path / "s", cap_s=None, runner=runner, may_start=lambda: next(answers)
    )
    assert code == 4
    assert len(runner.trains) == 2
    runner2 = FakeRunner()
    assert run(cells, results=results, scratch=tmp_path / "s", cap_s=None, runner=runner2) == 0
    assert len(runner2.trains) == len(cells) - 2


def test_complete_grid_returns_zero_outside_the_window(tmp_path: Path) -> None:
    cells = _cells()
    results = tmp_path / "r.jsonl"
    run(cells, results=results, scratch=tmp_path / "s", cap_s=None, runner=FakeRunner())
    runner = FakeRunner()
    code = run(cells, results=results, scratch=tmp_path / "s", cap_s=None, runner=runner, may_start=lambda: False)
    assert code == 0
    assert runner.trains == []


def test_window_bounds() -> None:
    window = run_grid._window("07:00-23:00")
    assert run_grid.window_open(window, run_grid.day_time(7, 0))
    assert run_grid.window_open(window, run_grid.day_time(22, 59))
    assert not run_grid.window_open(window, run_grid.day_time(23, 0))
    assert not run_grid.window_open(window, run_grid.day_time(6, 59))
    for bad in ("23:00-07:00", "07:00", "7-9x", "07:00-07:00"):
        with pytest.raises(argparse.ArgumentTypeError):
            run_grid._window(bad)


def _full_records(tmp_path: Path, cells: list[Cell]) -> tuple[list[dict], Path]:
    scratch = tmp_path / "s"
    results = tmp_path / "r.jsonl"
    run(cells, results=results, scratch=scratch, cap_s=None, runner=FakeRunner())
    for cell in cells:
        path = labels_path(scratch, cell)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
    return [json.loads(line) for line in results.read_text().splitlines()], scratch


def test_status_complete_grid_has_no_problem(tmp_path: Path) -> None:
    cells = _cells()
    records, scratch = _full_records(tmp_path, cells)
    assert run_grid.grid_status(cells, records, scratch) == []


def test_status_names_each_kind_of_problem(tmp_path: Path) -> None:
    cells = _cells()
    records, scratch = _full_records(tmp_path, cells)
    key = lambda i, t: f"{cells[i].key}|{t}"  # noqa: E731
    only_cold = [r for r in records if r["key"] != key(0, "warm")]
    by_key = {r["key"]: dict(r) for r in only_cold}
    by_key[key(1, "cold")].update(status="failed", skipped_reason="boom")
    by_key[key(2, "cold")].update(status="timed_out", skipped_reason="timed out after 2.0 h")
    by_key[key(3, "cold")].update(status="skipped", skipped_reason="not run: est. 3.0 h")
    by_key[key(4, "warm")].update(status="skipped", skipped_reason="skipped (cost)")  # no problem
    labels_path(scratch, cells[5]).unlink()
    problems = run_grid.grid_status(cells, list(by_key.values()), scratch)
    text = "\n".join(problems)
    assert f"missing: {cells[0].key}" in problems
    assert f"failed (cold): {cells[1].key}: boom" in text
    assert "timed out (cold)" in text
    assert f"capped (cold): {cells[3].key}" in text
    assert cells[4].key not in text
    assert f"missing labels: {cells[5].key}" in problems
    assert len(problems) == 5


def test_status_counts_nothing_measured_as_missing(tmp_path: Path) -> None:
    cells = _cells()
    problems = run_grid.grid_status(cells, [], tmp_path)
    assert len(problems) == len(cells)


def _good(cell: Cell, timing: str) -> str:
    return json.dumps({"key": f"{cell.key}|{timing}", "timing": timing, "status": "ok"}) + "\n"


def test_malformed_lines(tmp_path: Path) -> None:
    cell = _cells()[0]
    path = tmp_path / "r.jsonl"
    assert run_grid.malformed_lines(path) == []
    path.write_text(_good(cell, "cold") + "{bad\n" + _good(cell, "warm") + '{"a": 1}')
    assert run_grid.malformed_lines(path) == [2, 4]


def test_status_command_line_changes_no_file_and_exits_1(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    results = tmp_path / "r.jsonl"
    cell = _cells()[0]
    results.write_text(_good(cell, "cold") + "{torn")
    before = results.read_bytes()
    argv = ["--defaults", "--methods", "emeans-cpu", "--data", "random", "--sizes", "1000x32", "--seeds", "0"]
    argv += ["--status", "--results", str(results), "--scratch", str(tmp_path / "s")]
    code = _main(argv)
    out = capsys.readouterr().out
    assert code == 1
    assert f"{results}:2: malformed line" in out
    assert "expected 4, finished 0, missing 4" in out
    assert results.read_bytes() == before
    assert not (tmp_path / "s").exists()


def _main(argv: list[str]) -> int:
    old = sys.argv
    sys.argv = ["run_grid.py", *argv]
    try:
        return run_grid.main()
    finally:
        sys.argv = old


def test_status_exit_0_when_complete(tmp_path: Path) -> None:
    cells = defaults_grid(["emeans-cpu"], ["random"], seeds=(0,), sizes=((1_000, 32),))
    _, scratch = _full_records(tmp_path, cells)
    argv = ["--defaults", "--methods", "emeans-cpu", "--data", "random", "--sizes", "1000x32", "--seeds", "0"]
    assert _main([*argv, "--status", "--results", str(tmp_path / "r.jsonl"), "--scratch", str(scratch)]) == 0


@pytest.mark.parametrize(
    "argv",
    [
        ["--defaults", "--kind", "main"],
        ["--defaults", "--kind", "sweep"],
        ["--defaults", "--methods", "faiss-lloyd"],
        ["--sizes", "1000x32"],
        ["--settings", "core"],
    ],
)
def test_bad_combinations_exit_2(argv: list[str]) -> None:
    assert _main([*argv, "--status"]) == 2


# Torn lines: a kill during an append.


def _setup_torn(tmp_path: Path, text: str) -> tuple[Path, Path]:
    path = tmp_path / "r.jsonl"
    path.write_text(text)
    return path, tmp_path / "s"


def _check_repaired(path: Path, scratch: Path, cells: list[Cell]) -> None:
    run(cells, results=path, scratch=scratch, cap_s=None, runner=FakeRunner())
    assert path.read_text().endswith("\n")
    keys = [json.loads(line)["key"] for line in path.read_text().splitlines()]
    for cell in cells:
        assert keys.count(f"{cell.key}|cold") == 1
        assert keys.count(f"{cell.key}|warm") == 1


def test_repair_half_a_record(tmp_path: Path) -> None:
    cells = _cells()
    cold, warm = _good(cells[0], "cold"), _good(cells[0], "warm")
    path, scratch = _setup_torn(tmp_path, cold + warm + _good(cells[1], "cold") + warm[:25].replace("warm", "x"))
    run_grid.repair_tail(path, scratch)
    assert path.read_text() == cold + warm
    log = (scratch / "torn-lines.log").read_text()
    assert _good(cells[1], "cold").strip() in log
    assert warm[:25].replace("warm", "x") in log
    _check_repaired(path, scratch, cells)


def test_repair_whole_cold_then_cut_warm(tmp_path: Path) -> None:
    cells = _cells()
    path, scratch = _setup_torn(tmp_path, _good(cells[0], "cold") + _good(cells[0], "warm")[:20])
    _check_repaired(path, scratch, cells)


def test_repair_cold_without_warm_and_clean_end(tmp_path: Path) -> None:
    cells = _cells()
    path, scratch = _setup_torn(tmp_path, _good(cells[0], "cold") + _good(cells[0], "warm") + _good(cells[1], "cold"))
    run_grid.repair_tail(path, scratch)
    assert path.read_text() == _good(cells[0], "cold") + _good(cells[0], "warm")
    (tmp_path / "b").mkdir()
    path2, scratch2 = tmp_path / "b" / "r.jsonl", tmp_path / "b" / "s"
    path2.write_text(_good(cells[1], "cold"))
    _check_repaired(path2, scratch2, cells)


def test_repair_leaves_a_clean_file_alone(tmp_path: Path) -> None:
    cells = _cells()
    text = _good(cells[0], "cold") + _good(cells[0], "warm")
    path, scratch = _setup_torn(tmp_path, text)
    before = path.stat().st_ino
    run_grid.repair_tail(path, scratch)
    assert path.read_text() == text
    assert path.stat().st_ino == before
    assert not (scratch / "torn-lines.log").exists()


def test_repair_probes_file_only_cuts_the_torn_line(tmp_path: Path) -> None:
    path, scratch = _setup_torn(tmp_path, '{"key": "a", "seconds": 1.0}\n{"key": "b", "sec')
    run_grid.repair_tail(path, scratch)
    assert path.read_text() == '{"key": "a", "seconds": 1.0}\n'


def test_malformed_middle_line_is_reported_and_kept(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cells = _cells()
    text = _good(cells[0], "cold") + "{bad\n" + _good(cells[0], "warm")
    path, scratch = _setup_torn(tmp_path, text)
    run_grid.repair_tail(path, scratch)
    assert path.read_text() == text
    run(cells[:1], results=path, scratch=scratch, cap_s=None, runner=FakeRunner())
    assert "malformed line ignored" in capsys.readouterr().err
    assert "{bad" in path.read_text()
