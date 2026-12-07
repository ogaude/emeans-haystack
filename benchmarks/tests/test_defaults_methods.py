# SPDX-FileCopyrightText: 2026-present ogaude <ogaude.code@proton.me>
#
# SPDX-License-Identifier: Apache-2.0

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import methods
from data import load_dataset
from methods import METHODS, SETTINGS, MethodSpec, TrainResult
from score import save_labels, score

EXPECTED_SMALL = {
    "haystack": (5.0, "sample"),
    "p20-sample": (20.0, "sample"),
    "p5-kpp": (5.0, "k-means++"),
    "core": (20.0, "k-means++"),
}


def test_settings_order_and_names() -> None:
    assert list(SETTINGS) == ["haystack", "p20-sample", "p5-kpp", "core"]


@pytest.mark.parametrize(("n", "k"), [(1_000, 32), (10_000, 100), (10_000, 1_000), (100_000, 100)])
def test_expected_at_small_sizes(n: int, k: int) -> None:
    assert n * k <= 1e7
    for name, want in EXPECTED_SMALL.items():
        assert SETTINGS[name].expected(n, k) == want


def test_expected_at_the_limit_and_above() -> None:
    assert SETTINGS["core"].expected(10_000, 1_000) == (20.0, "k-means++")
    assert SETTINGS["core"].expected(10_000, 1_024) == (5.0, "sample")
    assert SETTINGS["haystack"].expected(10_000, 1_024) == (5.0, "sample")
    assert SETTINGS["p5-kpp"].expected(10_000, 1_024) == (5.0, "k-means++")


@pytest.mark.parametrize("name", list(SETTINGS))
def test_cpu_fit_reports_the_setting(name: str) -> None:
    x, _ = load_dataset("random", 600, 16)
    out = METHODS["emeans-cpu"].train(x, None, k=8, spherical=False, seed=0, passes=None, setting=SETTINGS[name])
    epochs, init = EXPECTED_SMALL[name]
    assert out.info["init"] == init
    assert out.passes_used == epochs


@pytest.mark.parametrize("name", list(SETTINGS))
def test_fit_gets_no_shared_start_with_a_setting(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    import emeans_core  # noqa: PLC0415

    seen: dict[str, Any] = {}
    real = emeans_core.fit

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(emeans_core, "fit", spy)
    x, _ = load_dataset("random", 600, 16)
    METHODS["emeans-cpu"].train(x, None, k=8, spherical=False, seed=0, passes=None, setting=SETTINGS[name])
    assert seen["_init_centroids"] is None
    assert seen["init"] == SETTINGS[name].init
    assert seen["nepochs"] == SETTINGS[name].nepochs


def test_fit_without_setting_keeps_shared_start(monkeypatch: pytest.MonkeyPatch) -> None:
    import emeans_core  # noqa: PLC0415

    from data import starts  # noqa: PLC0415

    seen: dict[str, Any] = {}
    real = emeans_core.fit

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(emeans_core, "fit", spy)
    x, _ = load_dataset("random", 600, 16)
    init = starts(x, 8, 0)
    out = METHODS["emeans-cpu"].train(x, init, k=8, spherical=False, seed=0, passes=None)
    assert seen["_init_centroids"] is init
    assert seen["init"] == "sample"
    assert seen["nepochs"] == 5.0
    assert out.info["init"] == "given"


def test_mismatch_raises_naming_both(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(methods, "SMALL_WORK", 1.0)  # the trainer's expectation now differs from core's behaviour
    x, _ = load_dataset("random", 600, 16)
    with pytest.raises(RuntimeError, match=r"expected 5 passes with init sample.*got 20 passes with init k-means\+\+"):
        METHODS["emeans-cpu"].train(x, None, k=8, spherical=False, seed=0, passes=None, setting=SETTINGS["core"])


def _run_worker(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path, argv: list[str]
) -> tuple[dict[str, Any], list[str], dict[str, Any]]:
    import worker  # noqa: PLC0415

    calls: list[str] = []
    seen: dict[str, Any] = {}

    def train(x: np.ndarray, init: np.ndarray | None, **kwargs: Any) -> TrainResult:
        calls.append("train")
        seen.update(kwargs)
        seen["init"] = init
        centroids = np.zeros((kwargs["k"], x.shape[1]), dtype=np.float32)
        return TrainResult(centroids, 1.0, {"train_seconds": 0.1, "assign_ns": 5_000_000})

    real = METHODS["faiss-lloyd"]
    spec = MethodSpec(
        "faiss-lloyd",
        real.engine,
        real.device,
        real.default_passes,
        train,
        lambda: None,
        lambda: calls.append("prepare"),
    )
    monkeypatch.setattr(worker, "METHODS", {**METHODS, "faiss-lloyd": spec})
    base = ["worker.py", "--method", "faiss-lloyd", "--data", "random", "--n", "500", "--d", "8", "--k", "4"]
    base += ["--seed", "0", "--scratch", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", [*base, *argv])
    assert worker.main() == 0
    return json.loads(capsys.readouterr().out.strip().splitlines()[-1]), calls, seen


def test_worker_prepares_before_training_with_a_setting(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    rec, calls, seen = _run_worker(monkeypatch, capsys, tmp_path, ["--setting", "p5-kpp", "--warm", "yes"])
    assert calls == ["prepare", "train", "train"]
    assert seen["init"] is None
    assert seen["setting"] is SETTINGS["p5-kpp"]
    assert rec["centroids_path"].endswith("-rp5-kpp.npy")
    assert rec["passes_requested"] == 5.0
    assert rec["info"]["train_seconds_cold"] == 0.1
    assert rec["info"]["assign_seconds_cold"] == pytest.approx(0.005)
    assert rec["info"]["assign_seconds_warm"] == pytest.approx(0.005)


def test_worker_does_not_prepare_without_a_setting(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    rec, calls, seen = _run_worker(monkeypatch, capsys, tmp_path, [])
    assert calls == ["train"]
    assert seen["init"] is not None
    assert "setting" not in seen
    assert "-r" not in Path(rec["centroids_path"]).name.split("-p")[-1]


def test_worker_rejects_setting_with_passes(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    with pytest.raises(SystemExit) as exc:
        _run_worker(monkeypatch, capsys, tmp_path, ["--setting", "core", "--passes", "5"])
    assert exc.value.code == 2


def test_labels_out_matches_score(tmp_path: Path) -> None:
    import subprocess  # noqa: PLC0415

    here = Path(__file__).resolve().parent.parent
    x, _ = load_dataset("random", 1500, 16)
    centroids = x[:6].copy()
    np.save(tmp_path / "c.npy", centroids, allow_pickle=False)
    out = tmp_path / "sub" / "labels.npy"
    cmd = [sys.executable, "-I", str(here / "score.py"), "--data", "random", "--n", "1500", "--d", "16"]
    cmd += ["--centroids", str(tmp_path / "c.npy"), "--labels-out", str(out)]
    done = subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=here)
    assert set(json.loads(done.stdout)) == {"objective", "objective_sum", "n", "k"}
    labels = np.load(out, allow_pickle=False)
    assert labels.dtype == np.int32
    np.testing.assert_array_equal(labels, score(x, centroids)[2])
    assert [p.name for p in out.parent.iterdir()] == ["labels.npy"]


def test_save_labels_leaves_no_temp_file_on_error(tmp_path: Path) -> None:
    class Boom:
        def astype(self, _dtype: object) -> None:
            msg = "boom"
            raise ValueError(msg)

    with pytest.raises(ValueError, match="boom"):
        save_labels(tmp_path / "l.npy", Boom())  # type: ignore[arg-type]
    assert list(tmp_path.iterdir()) == []
