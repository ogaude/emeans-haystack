# SPDX-FileCopyrightText: 2026-present ogaude <ogaude.code@proton.me>
#
# SPDX-License-Identifier: Apache-2.0

import json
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
