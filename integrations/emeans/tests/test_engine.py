# SPDX-FileCopyrightText: 2026-present ogaude <ogaude.code@proton.me>
#
# SPDX-License-Identifier: Apache-2.0

import json
import logging
import math
import subprocess
import sys
import types
import warnings
from typing import Any

import emeans_core
import numpy as np
import pytest
from emeans_core import Backend, EnvInfo, FitOutput, _select

from haystack_integrations.components.preprocessors.emeans import _engine

REPORT_KEYS = {
    "backend",
    "assignment_backend",
    "device_name",
    "precision_used",
    "fallback_reason",
    "memory_estimate_bytes",
    "emeans_source",
    "faiss_version",
    "nepochs",
    "batch_size",
    "alpha0",
    "n_splits",
    "imbalance",
    "unused_threshold",
    "train_seconds",
    "n_train",
    "recipe",
    "rung",
    "engine",
    "fallback_code",
    "init",
}


@pytest.fixture(autouse=True)
def _reset_cuda_warning() -> None:
    _engine._reset_warnings()


class FakeGpuBackend:
    """A GPU rung that records the kwargs `supported_precisions` was called with."""

    name = "fake-rung"
    kind = "gpu"

    def __init__(self, supported: tuple[str, ...], listed: tuple[str, ...] | None = None) -> None:
        self._supported = supported
        self._listed = supported if listed is None else listed
        self.calls: list[dict[str, Any]] = []

    def supported_precisions(self, **kwargs: Any) -> tuple[str, ...]:
        self.calls.append(kwargs)
        return self._supported if kwargs["probe"] else self._listed


def _info(**overrides: Any) -> dict[str, Any]:
    info: dict[str, Any] = {
        "train_ns": 2_500_000_000,
        "transfer_ns": 0,
        "assign_ns": 1,
        "backend_detail": "cpu",
        "device_name": "cpu",
        "engine": "faiss-cpu 1.16.1 NumpyEmeans",
        "assignment_backend": None,
        "init": "sample",
        "nepochs": 5,
        "batch_size": 64,
        "alpha0": None,
        "n_splits": 1,
        "imbalance": None,
        "unused_threshold": 0.1,
        "n_train": 300,
        "recipe": "default",
        "faiss_version": "1.16.1",
        "torch_version": None,
        "emeans_rocm_version": None,
        "rung": None,
        "selection_note": None,
        "memory_estimate_bytes": None,
        "fallback_code": None,
        "fallback_reason": None,
    }
    info.update(overrides)
    return info


def _output(backend: str = "cpu", precision: str = "fp32", **info: Any) -> FitOutput:
    return FitOutput(
        centroids=np.zeros((2, 2), np.float32),
        labels=np.zeros(3, np.int64),
        backend=backend,
        precision=precision,
        info=_info(**info),
    )


class TestMapDevice:
    @pytest.mark.parametrize("device", ["cpu", "auto", "gpu", "rocm"])
    def test_passthrough_without_warning(self, device: str) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert _engine.map_device(device) == device

    def test_cuda_maps_to_gpu_and_warns_once(self) -> None:
        with pytest.warns(DeprecationWarning) as record:
            assert _engine.map_device("cuda") == "gpu"
        message = str(record[0].message)
        assert "'gpu'" in message
        assert "'rocm'" in message
        with warnings.catch_warnings(record=True) as again:
            warnings.simplefilter("always")
            assert _engine.map_device("cuda") == "gpu"
        assert not [w for w in again if issubclass(w.category, DeprecationWarning)]

    def test_cuda_raises_every_time_with_warnings_as_errors(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for _ in range(2):
                with pytest.raises(DeprecationWarning):
                    _engine.map_device("cuda")

    def test_unknown_device_raises(self) -> None:
        with pytest.raises(ValueError, match="device must be one of"):
            _engine.map_device("tpu")

    def test_devices_contents(self) -> None:
        assert {"gpu", "rocm", "cuda"} <= set(_engine.DEVICES)


class FakeRung:
    """A GPU rung whose probe passes (`None`), fails with a reason, or raises."""

    def __init__(
        self, name: str, outcome: str | Exception | None, assignment_backend: str = "auto", engine: str | None = None
    ) -> None:
        self.name = name
        self.assignment_backend = assignment_backend
        self.engine = engine
        self._outcome = outcome

    def usable(self, _env: EnvInfo) -> str | None:
        if isinstance(self._outcome, Exception):
            raise self._outcome
        return self._outcome


class TestSelectBackendWarnings:
    """What 0.1.3 logged on every run is logged on every run, as one line."""

    @staticmethod
    def _select(
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        env: EnvInfo,
        rungs: tuple[FakeRung, ...] = (),
        warn: bool = True,
    ) -> list[list[str]]:
        """Select a backend three times and return the warnings of each call, emeans-core's included."""
        monkeypatch.setattr(_select, "detect_environment", lambda: env)
        monkeypatch.setattr(_engine, "default_rungs", lambda: rungs)
        calls = []
        for _ in range(3):
            caplog.clear()
            with caplog.at_level(logging.WARNING):
                _engine.select_backend(device="auto", n=100, k=4, gpu_threshold=1, warn=warn)
            calls.append([r.getMessage() for r in caplog.records])
        return calls

    def test_unusable_gpu_is_reported_every_time(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        env = EnvInfo(True, False, False, False, mismatch_reason="AMD GPU found but PyTorch is not a ROCm build")
        expected = ["AMD GPU found but PyTorch is not a ROCm build; used the CPU"]
        assert self._select(monkeypatch, caplog, env) == [expected] * 3

    @pytest.mark.parametrize("torch_importable", [True, False])
    def test_machine_without_gpu_is_silent(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, torch_importable: bool
    ) -> None:
        env = EnvInfo(torch_importable, False, False, False)
        assert self._select(monkeypatch, caplog, env) == [[]] * 3

    def test_no_usable_rung_is_reported_every_time(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        env = EnvInfo(True, True, False, False, "Fake GPU")
        calls = self._select(monkeypatch, caplog, env, (FakeRung("native", "kernel failed"),))
        assert calls == [["no GPU backend usable: native: kernel failed; used the CPU"]] * 3

    def test_warn_false_is_silent(self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
        env = EnvInfo(True, True, False, False, "Fake GPU")
        calls = self._select(monkeypatch, caplog, env, (FakeRung("native", "kernel failed"),), warn=False)
        assert calls == [[]] * 3

    def test_probe_out_of_memory_is_reported_every_time(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        env = EnvInfo(True, True, False, False, "Fake GPU")
        rungs = (FakeRung("nvidia-auto", MemoryError("full")), FakeRung("nvidia-triton", None, "triton"))
        calls = self._select(monkeypatch, caplog, env, rungs)
        assert calls == [["GPU probe ran out of memory on nvidia-auto; using nvidia-triton"]] * 3

    def test_stock_engine_is_reported_every_time_and_native_rung_once(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        env = EnvInfo(True, True, True, True, "Fake GPU")
        triton = FakeRung("rocm-triton", "kernel failed")
        stock = self._select(monkeypatch, caplog, env, (triton, FakeRung("native-stock", None, "native", "faiss")))
        assert [len(call) for call in stock] == [1, 1, 1]
        assert "stock faiss e-means engine" in stock[2][0]
        native = self._select(monkeypatch, caplog, env, (triton, FakeRung("native", None, "native")))
        assert [len(call) for call in native] == [1, 0, 0]
        assert "using native FP32" in native[0][0]


class TestResolvePrecision:
    def test_cpu_backend(self) -> None:
        cpu = Backend("cpu", "cpu")
        assert _engine.resolve_precision(cpu, "auto", spherical=True) == ("fp32", None)
        assert _engine.resolve_precision(cpu, "fp32", spherical=True) == ("fp32", None)
        precision, message = _engine.resolve_precision(cpu, "bf16", spherical=True)
        assert precision == "fp32"
        assert message is not None
        assert "bf16" in message
        assert "cpu" in message

    def test_native_rung(self) -> None:
        native = Backend("native", "Fake GPU", "native")
        assert _engine.resolve_precision(native, "auto", spherical=True) == ("fp32", None)
        precision, message = _engine.resolve_precision(native, "bf16", spherical=True)
        assert precision == "fp32"
        assert message is not None

    def test_fp32_does_not_call_backend(self) -> None:
        fake = FakeGpuBackend(("fp32", "bf16"))
        assert _engine.resolve_precision(fake, "fp32", spherical=True) == ("fp32", None)
        assert fake.calls == []

    def test_auto_probes_and_picks_bf16(self) -> None:
        fake = FakeGpuBackend(("fp32", "bf16"))
        assert _engine.resolve_precision(fake, "auto", spherical=False) == ("bf16", None)
        assert fake.calls == [{"spherical": False, "probe": True}]

    @pytest.mark.parametrize("precision", ["bf16", "fp16"])
    def test_explicit_probes(self, precision: str) -> None:
        fake = FakeGpuBackend(("fp32", "bf16", "fp16"))
        assert _engine.resolve_precision(fake, precision, spherical=True) == (precision, None)
        assert fake.calls == [{"spherical": True, "probe": True}]

    def test_explicit_unsupported_falls_back_with_message(self) -> None:
        fake = FakeGpuBackend(("fp32", "bf16"))
        precision, message = _engine.resolve_precision(fake, "fp16", spherical=True)
        assert precision == "fp32"
        assert message == "precision 'fp16' is not supported on the fake-rung backend; using fp32"

    @pytest.mark.parametrize(("requested", "wanted"), [("auto", "bf16"), ("bf16", "bf16"), ("fp16", "fp16")])
    def test_listed_precision_whose_probe_did_not_pass_is_always_reported(self, requested: str, wanted: str) -> None:
        fake = FakeGpuBackend(("fp32",), listed=("fp32", "bf16", "fp16"))
        precision, message = _engine.resolve_precision(fake, requested, spherical=True)
        assert precision == "fp32"
        assert message is not None
        assert f"'{wanted}' did not pass its probe" in message
        assert "out of memory" in message
        assert "not supported" not in message

    def test_probe_dropped_fp32(self) -> None:
        assert _engine.resolve_precision(FakeGpuBackend(("bf16",)), "auto", spherical=True) == ("bf16", None)

    def test_empty_support(self) -> None:
        assert _engine.resolve_precision(FakeGpuBackend(()), "auto", spherical=True) == ("fp32", None)


class TestSourceLabel:
    def test_cpu_engine(self) -> None:
        assert _engine.source_label("faiss-cpu 1.16.1 NumpyEmeans", "1.16.1") == "faiss-cpu 1.16.1"

    def test_emeans_rocm(self) -> None:
        assert _engine.source_label("emeans-rocm 0.2.9", "1.16.1") == "emeans-rocm 0.2.9"

    def test_stock_gpu(self) -> None:
        assert _engine.source_label("faiss.contrib.e_means (faiss 1.16.1)", "1.16.1") == "faiss-cpu 1.16.1"


class TestFitReport:
    def test_cpu_output(self) -> None:
        out = _output()
        report = _engine.fit_report(out)
        assert set(report) == REPORT_KEYS
        assert report["nepochs"] == 5.0
        assert report["init"] == "sample"
        assert isinstance(report["nepochs"], float)
        assert isinstance(report["imbalance"], float)
        assert math.isnan(report["imbalance"])
        assert report["train_seconds"] == 2.5
        assert report["backend"] == "cpu"
        assert report["precision_used"] == out.precision
        assert report["rung"] is None
        assert report["engine"] == "faiss-cpu 1.16.1 NumpyEmeans"
        assert report["emeans_source"] == "faiss-cpu 1.16.1"
        assert report["fallback_code"] is None

    def test_fallback_reason_uses_selection_note(self) -> None:
        note = "native chosen because rocm-triton failed"
        assert _engine.fit_report(_output(selection_note=note))["fallback_reason"] == note

    def test_fallback_reason_wins_over_note(self) -> None:
        report = _engine.fit_report(_output(fallback_reason="gpu failed", selection_note="note"))
        assert report["fallback_reason"] == "gpu failed"

    def test_real_cpu_fit_has_plain_types(self) -> None:
        rng = np.random.default_rng(0)
        for d, threshold in ((2, 0.0), (8, 0.1)):
            x = rng.standard_normal((300, d)).astype(np.float32)
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            out = emeans_core.fit(x, 4, spherical=True, device="cpu", init="sample", nepochs=5.0, gpu_threshold=1e10)
            report = _engine.fit_report(out)
            assert set(report) == REPORT_KEYS
            assert report["unused_threshold"] == threshold
            for key, value in report.items():
                assert value is None or type(value) in (int, float, str, bool, dict), (key, type(value))

    def test_report_is_json_serialisable(self) -> None:
        json.dumps(_engine.fit_report(_output()))


class TestBackendHint:
    def test_cpu_returns_none_without_importing_torch(self) -> None:
        assert _engine.backend_hint(_output(backend="cpu")) is None

    def _gpu(self, assignment_backend: str = "native") -> FitOutput:
        return _output(backend="gpu", assignment_backend=assignment_backend)

    def _fake_torch(self, monkeypatch: pytest.MonkeyPatch, hip: str | None) -> None:
        fake = types.SimpleNamespace(version=types.SimpleNamespace(hip=hip))
        monkeypatch.setitem(sys.modules, "torch", fake)

    def test_hint_on_rocm_native_without_rocm_package(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._fake_torch(monkeypatch, "6.4")
        monkeypatch.setattr(_engine, "backend_info", lambda: {"emeans_rocm_usable": False})
        assert _engine.backend_hint(self._gpu()) == (
            '(pip install "emeans-haystack[rocm]" for Triton kernels and BF16/FP16 on RX 9000 GPUs)'
        )

    def test_no_hint_when_rocm_package_usable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._fake_torch(monkeypatch, "6.4")
        monkeypatch.setattr(_engine, "backend_info", lambda: {"emeans_rocm_usable": True})
        assert _engine.backend_hint(self._gpu()) is None

    def test_no_hint_without_hip(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._fake_torch(monkeypatch, None)
        monkeypatch.setattr(_engine, "backend_info", lambda: {"emeans_rocm_usable": False})
        assert _engine.backend_hint(self._gpu()) is None

    def test_no_hint_on_triton_assignment(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._fake_torch(monkeypatch, "6.4")
        monkeypatch.setattr(_engine, "backend_info", lambda: {"emeans_rocm_usable": False})
        assert _engine.backend_hint(self._gpu("triton")) is None


def test_import_loads_neither_torch_nor_faiss() -> None:
    # Load the module file on its own: the package __init__ imports components that use faiss.
    code = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('engine_under_test', {_engine.__file__!r})\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(module)\n"
        "assert 'torch' not in sys.modules and 'faiss' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)  # noqa: S603


class TestCoreWarnings:
    def test_warnings_are_forwarded_only_inside_the_context(self, caplog: pytest.LogCaptureFixture) -> None:
        core = logging.getLogger("emeans_core")
        with caplog.at_level(logging.INFO):
            core.warning("before %d", 1)
            with _engine.core_warnings_in_haystack_logs():
                core.warning("a {brace} and 100%% of %s", "rows")
                core.info("info")
            core.warning("after")
        assert [(r.name, r.levelname, r.getMessage()) for r in caplog.records] == [
            ("emeans_core", "WARNING", "before 1"),
            (_engine.__name__, "WARNING", "a {brace} and 100% of rows"),
            ("emeans_core", "INFO", "info"),
            ("emeans_core", "WARNING", "after"),
        ]
