# SPDX-FileCopyrightText: 2026-present ogaude <ogaude.code@proton.me>
#
# SPDX-License-Identifier: Apache-2.0

import importlib
import importlib.metadata
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from data import starts
from methods import METHODS

HERE = Path(__file__).resolve().parent.parent
GPU_METHODS = ("emeans-gpu-native-fp32", "emeans-gpu-triton-fp32", "emeans-gpu-triton-bf16")
HAS_TORCH = importlib.util.find_spec("torch") is not None


def _gpu_visible() -> bool:
    if not HAS_TORCH:
        return False
    torch = importlib.import_module("torch")
    return bool(torch.cuda.is_available())


def _emeans_rocm() -> bool:
    from emeans_core import backend_info  # noqa: PLC0415

    return bool(backend_info(include_gpu=False)["emeans_rocm_usable"])


requires_gpu = pytest.mark.skipif(not _gpu_visible(), reason="needs torch with a visible GPU")
requires_stock = pytest.mark.skipif(
    not _gpu_visible() or _emeans_rocm(), reason="needs the bench-gpu env (stock e-means)"
)
requires_emeans_rocm = pytest.mark.skipif(
    not _gpu_visible() or not _emeans_rocm(), reason="needs the bench-gpu-fork env (emeans-rocm installed)"
)


def _data() -> tuple[np.ndarray, np.ndarray]:
    x = np.random.default_rng(0).standard_normal((20_000, 64)).astype(np.float32)
    return x, starts(x, 64, 0)


@pytest.mark.gpu
@requires_stock
def test_native_fp32_cell() -> None:
    x, init = _data()
    res = METHODS["emeans-gpu-native-fp32"].train(x, init, k=64, spherical=False, seed=0, passes=None)
    assert res.centroids.dtype == np.float32
    assert res.centroids.shape == (64, 64)
    assert res.info["backend"] == "gpu-pytorch"
    assert res.info["precision_used"] == "fp32"
    assert res.info["n_train"] == 20_000
    assert res.passes_used == 5.0


@pytest.mark.gpu
@requires_emeans_rocm
@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_triton_cells(precision: str) -> None:
    x, init = _data()
    res = METHODS[f"emeans-gpu-triton-{precision}"].train(x, init, k=64, spherical=False, seed=0, passes=None)
    assert res.centroids.shape == (64, 64)
    assert res.info["backend"] == "gpu-triton"
    assert res.info["precision_used"] == precision


@pytest.mark.gpu
@requires_stock
def test_wrong_env_fails_loudly() -> None:
    x, init = _data()
    with pytest.raises(RuntimeError, match="gpu-triton"):
        METHODS["emeans-gpu-triton-fp32"].train(x, init, k=64, spherical=False, seed=0, passes=None)


def test_available_reasons() -> None:
    for name in GPU_METHODS:
        spec = METHODS[name]
        assert spec.device == "gpu"
        assert spec.engine == "e-means"
        reason = spec.available()
        if not HAS_TORCH:
            assert reason is not None
            assert "torch" in reason
        elif not _gpu_visible():
            assert reason is not None
        elif name.startswith("emeans-gpu-triton-"):
            if _emeans_rocm():
                assert reason is None
            else:
                assert reason is not None
                assert "bench-gpu-fork" in reason
        elif _emeans_rocm():
            assert reason is not None
            assert "bench-gpu env" in reason
        else:
            assert reason is None


def _expected_label(engine: str) -> str:
    import faiss  # noqa: PLC0415
    from haystack_integrations.components.preprocessors.emeans._engine import source_label  # noqa: PLC0415

    return source_label(engine, str(faiss.__version__))


def test_versions_record_emeans_source() -> None:
    from emeans_core import backend_info  # noqa: PLC0415

    import worker  # noqa: PLC0415

    source = worker._versions()["emeans_source"]
    assert source == _expected_label(backend_info(include_gpu=False)["gpu_engine"])
    assert source is not None
    if _emeans_rocm():
        assert source.startswith("emeans-rocm ")
    else:
        assert source.startswith("faiss-cpu ")


def test_versions_record_emeans_core() -> None:
    import emeans_core  # noqa: PLC0415

    import worker  # noqa: PLC0415

    assert worker._versions()["emeans_core"] == emeans_core.__version__
    assert worker._versions("faiss-lloyd")["emeans_core"] == emeans_core.__version__


def test_versions_record_engine_per_method() -> None:
    from emeans_core import backend_info  # noqa: PLC0415

    import worker  # noqa: PLC0415

    facts = backend_info(include_gpu=False)
    # CPU e-means always runs the stock faiss-cpu engine, whatever env the cell runs in.
    cpu_label = worker._versions("emeans-cpu")["emeans_source"]
    assert cpu_label == _expected_label(facts["cpu_engine"])
    assert cpu_label is not None
    assert cpu_label.startswith("faiss-cpu ")
    # Lloyd baselines run no e-means engine.
    assert worker._versions("faiss-lloyd")["emeans_source"] is None
    assert worker._versions("sklearn-lloyd")["emeans_source"] is None
    for method in GPU_METHODS:
        assert worker._versions(method)["emeans_source"] == _expected_label(facts["gpu_engine"])


@pytest.mark.gpu
@requires_gpu
def test_worker_gpu_fields(tmp_path: Path) -> None:
    method = "emeans-gpu-triton-bf16" if _emeans_rocm() else "emeans-gpu-native-fp32"
    cmd = [
        sys.executable, "-I", str(HERE / "worker.py"), "--method", method, "--data", "random", "--n", "20000",
        "--d", "64", "--k", "64", "--seed", "0", "--warm", "yes", "--scratch", str(tmp_path),
    ]  # fmt: skip
    out = subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=HERE)
    rec = json.loads(out.stdout.strip().splitlines()[-1])
    assert rec["transfer_s"] > 0
    assert rec["cold_s"] > 0
    assert rec["warm_s"] > 0
    assert rec["info"]["train_seconds"] > 0
    assert rec["host"]["gpu"]
    assert rec["versions"]["torch"]
    assert rec["versions"]["hip"]
    assert rec["info"]["triton_cache"] in ("persistent", "cleared")


def _run_worker_in_process(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    name: str,
    info: dict,
    warm_info: dict | None = None,
) -> dict:
    import worker  # noqa: PLC0415
    from methods import MethodSpec, TrainResult  # noqa: PLC0415

    real = METHODS[name]
    # The first call is the cold fit; with `warm_info` set, a second (warm) fit returns that info.
    infos = [info] if warm_info is None else [info, warm_info]

    def train(x: np.ndarray, init: np.ndarray, **kwargs: object) -> TrainResult:  # noqa: ARG001
        return TrainResult(init.astype(np.float32), 1.0, dict(infos.pop(0)))

    fake = MethodSpec(name, real.engine, real.device, real.default_passes, train, lambda: None)
    monkeypatch.setattr(worker, "METHODS", {**METHODS, name: fake})
    monkeypatch.setattr(worker, "_gpu_versions", lambda: {"torch": None, "hip": None})
    monkeypatch.setattr(worker, "_gpu_name", lambda: "fake gpu")
    argv = ["worker.py", "--method", name, "--data", "random", "--n", "500", "--d", "8", "--k", "4", "--seed", "0"]
    argv += ["--warm", "no" if warm_info is None else "yes"]
    monkeypatch.setattr(sys, "argv", [*argv, "--scratch", str(tmp_path)])
    assert worker.main() == 0
    return json.loads(capsys.readouterr().out.strip().splitlines()[-1])


def test_worker_record_uses_fit_engine_label(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    info = {"emeans_source": "faiss-cpu 0.0.1-fit", "train_seconds": 0.1}
    rec = _run_worker_in_process(monkeypatch, capsys, tmp_path, "emeans-gpu-triton-bf16", info)
    assert rec["versions"]["emeans_source"] == "faiss-cpu 0.0.1-fit"
    assert rec["info"]["emeans_source"] == "faiss-cpu 0.0.1-fit"


def test_worker_record_labels_a_warm_fit_on_another_engine(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    cold = {"emeans_source": "emeans-rocm 0.2.5", "train_seconds": 0.1}
    warm = {"emeans_source": "faiss-cpu 1.16.0", "train_seconds": 0.1}
    rec = _run_worker_in_process(monkeypatch, capsys, tmp_path, "emeans-gpu-triton-bf16", cold, warm)
    assert rec["warm_status"] == "measured"
    assert rec["info"]["emeans_source"] == "emeans-rocm 0.2.5"
    assert rec["info"]["emeans_source_warm"] == "faiss-cpu 1.16.0"
    assert rec["versions"]["emeans_source"] == "mixed: emeans-rocm 0.2.5, faiss-cpu 1.16.0"


def test_worker_record_warm_fit_on_same_engine_keeps_one_label(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    info = {"emeans_source": "emeans-rocm 0.2.5", "train_seconds": 0.1}
    rec = _run_worker_in_process(monkeypatch, capsys, tmp_path, "emeans-gpu-triton-bf16", info, dict(info))
    assert rec["warm_status"] == "measured"
    assert "emeans_source_warm" not in rec["info"]
    assert rec["versions"]["emeans_source"] == "emeans-rocm 0.2.5"


def test_worker_record_lloyd_keeps_no_engine(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    rec = _run_worker_in_process(monkeypatch, capsys, tmp_path, "faiss-lloyd", {"train_seconds": 0.1})
    assert rec["versions"]["emeans_source"] is None


def test_worker_record_falls_back_to_env_label(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    import worker  # noqa: PLC0415

    rec = _run_worker_in_process(monkeypatch, capsys, tmp_path, "emeans-cpu", {"train_seconds": 0.1})
    assert rec["versions"]["emeans_source"] == worker._versions("emeans-cpu")["emeans_source"]
    assert rec["versions"]["emeans_source"] is not None


def _fake_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeTorch:
        class cuda:  # noqa: N801
            @staticmethod
            def is_available() -> bool:
                return True

    monkeypatch.setitem(sys.modules, "torch", FakeTorch)


def _facts(*, usable: bool) -> dict[str, object]:
    return {
        "cpu_engine": "faiss-cpu 1.16.0 NumpyEmeans",
        "gpu_engine": "emeans-rocm 0.2.6" if usable else "faiss-cpu 1.16.0 torch",
        "emeans_rocm_usable": usable,
        "emeans_rocm_supported": ">=0.2.5,<0.3",
    }


def test_gpu_reason_refuses_out_of_range_emeans_rocm(monkeypatch: pytest.MonkeyPatch) -> None:
    import emeans_core  # noqa: PLC0415

    import methods  # noqa: PLC0415
    import precision  # noqa: PLC0415

    _fake_torch(monkeypatch)
    monkeypatch.setattr(emeans_core, "backend_info", lambda **_kw: _facts(usable=False))
    monkeypatch.setattr(importlib.metadata, "version", lambda _dist: "0.3.0")
    assert methods._gpu_reason(want_emeans_rocm=True) == "needs the bench-gpu-fork env (emeans-rocm installed)"
    assert methods._gpu_reason(want_emeans_rocm=False) is None
    refusal = precision._gpu_refusal()
    assert refusal is not None
    assert "emeans-rocm 0.3.0 is outside the supported range >=0.2.5,<0.3" in refusal
    # The study refuses to run, so the refusal must not also claim a fallback to the stock engine.
    assert "stock" not in refusal


def test_gpu_reason_accepts_in_range_emeans_rocm(monkeypatch: pytest.MonkeyPatch) -> None:
    import emeans_core  # noqa: PLC0415

    import methods  # noqa: PLC0415
    import precision  # noqa: PLC0415

    _fake_torch(monkeypatch)
    monkeypatch.setattr(emeans_core, "backend_info", lambda **_kw: _facts(usable=True))
    assert methods._gpu_reason(want_emeans_rocm=True) is None
    assert methods._gpu_reason(want_emeans_rocm=False) == "needs the bench-gpu env (stock e-means)"
    assert precision._gpu_refusal() is None


@pytest.mark.parametrize("transfer_ns", [None, 250_000_000])
def test_worker_cold_time_subtracts_assign_and_transfer(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path, transfer_ns: int | None
) -> None:
    import worker  # noqa: PLC0415

    clock = iter([0.0, 10.0, 10.0, 30.0])
    monkeypatch.setattr(worker.time, "perf_counter", lambda: next(clock))
    cold = {"train_seconds": 0.1, "assign_ns": 2_000_000_000, "transfer_ns": transfer_ns}
    warm_ns = None if transfer_ns is None else 50_000_000
    warm = {"train_seconds": 0.1, "assign_ns": 4_000_000_000, "transfer_ns": warm_ns}
    rec = _run_worker_in_process(monkeypatch, capsys, tmp_path, "emeans-gpu-triton-bf16", cold, warm)
    extra = (transfer_ns or 0) / 1e9
    assert rec["cold_s"] == pytest.approx(10.0 - 2.0 - extra)
    assert rec["warm_s"] == pytest.approx(20.0 - 4.0 - (warm_ns or 0) / 1e9)
    assert rec["warm_transfer_s"] == (None if warm_ns is None else pytest.approx(0.05))
    assert rec["transfer_s"] == (None if transfer_ns is None else pytest.approx(0.25))
