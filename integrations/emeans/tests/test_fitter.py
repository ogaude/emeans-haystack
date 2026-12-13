# SPDX-FileCopyrightText: 2026-present ogaude <ogaude.code@proton.me>
#
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import logging
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import pytest
from emeans_core import Backend, FitOutput, GpuMemoryError
from emeans_core import _backend as core_backend
from haystack import Document

from haystack_integrations.components.preprocessors.emeans import EmeansFitter, _engine, fitter
from haystack_integrations.components.preprocessors.emeans._model import METADATA_KEYS, load_model

MakeDocs = Callable[..., list[Document]]

STATS_TYPES: dict[str, type] = {
    "k": int,
    "d": int,
    "n_documents": int,
    "n_skipped": int,
    "n_train": int,
    "spherical": bool,
    "backend": str,
    "assignment_backend": str,
    "device_name": str,
    "precision_used": str,
    "emeans_source": str,
    "faiss_version": str,
    "nepochs": float,
    "batch_size": int,
    "alpha0": float,
    "n_splits": int,
    "imbalance": float,
    "train_seconds": float,
    "unused_threshold": float,
    "engine": str,
    "init": str,
}
NULLABLE_STATS = ("fallback_reason", "memory_estimate_bytes", "rung", "fallback_code")
STATS_KEYS = {*STATS_TYPES, *NULLABLE_STATS}


def warnings_in(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.levelname == "WARNING"]


def set_embedding(docs: list[Document], index: int, embedding: list[float] | None) -> None:
    docs[index] = dataclasses.replace(docs[index], embedding=embedding)


def make_fitter(tmp_path: Path, **kwargs: Any) -> EmeansFitter:
    params: dict[str, Any] = {"model_path": str(tmp_path / "m.npz"), "k": 4, "nepochs": 2.0}
    params.update(kwargs)
    return EmeansFitter(**params)


class TestInit:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"k": None},
            {"k": 2, "target_cluster_size": 5},
            {"k": 0},
            {"k": True},
            {"k": None, "target_cluster_size": 0},
            {"nepochs": 0},
            {"nepochs": -1},
            {"nepochs": True},
            {"nepochs": float("inf")},
            {"nepochs": float("nan")},
            {"nepochs": "5"},
            {"spherical": "no"},
            {"spherical": 1},
            {"deterministic": "yes"},
            {"overwrite": "no"},
            {"seed": "1"},
            {"seed": 1.0},
            {"seed": True},
            {"gpu_threshold": "big"},
            {"gpu_threshold": float("nan")},
            {"gpu_threshold": True},
            {"max_points_per_centroid": 0},
            {"max_points_per_centroid": True},
            {"device": "tpu"},
            {"precision": "int8"},
            {"init": "random"},
            {"init": "plusplus"},
            {"init": None},
        ],
    )
    def test_invalid(self, tmp_path: Path, kwargs: dict[str, Any]) -> None:
        with pytest.raises(ValueError):
            make_fitter(tmp_path, **kwargs)

    def test_numpy_integers_accepted_and_stored_as_int(self, tmp_path: Path) -> None:
        f = make_fitter(tmp_path, k=np.int64(3), seed=np.int32(7), max_points_per_centroid=np.int64(50))
        assert (type(f.k), type(f.seed), type(f.max_points_per_centroid)) == (int, int, int)
        assert (f.k, f.seed, f.max_points_per_centroid) == (3, 7, 50)

    def test_no_filesystem_access(self, tmp_path: Path) -> None:
        EmeansFitter(model_path=str(tmp_path / "missing" / "m.npz"), k=2)

    def test_to_from_dict_round_trip(self, tmp_path: Path) -> None:
        params: dict[str, Any] = {
            "model_path": str(tmp_path / "x.npz"),
            "k": None,
            "target_cluster_size": 7,
            "spherical": False,
            "nepochs": 3.5,
            "precision": "bf16",
            "device": "cpu",
            "gpu_threshold": 123.0,
            "seed": 99,
            "deterministic": True,
            "max_points_per_centroid": 50,
            "overwrite": True,
            "init": "k-means++",
        }
        data = EmeansFitter(**params).to_dict()
        assert set(data["init_parameters"]) == set(params)
        assert data["init_parameters"] == params
        restored = EmeansFitter.from_dict(data)
        for name, value in params.items():
            assert getattr(restored, name) == value


class TestDefaults:
    @staticmethod
    def _recorded_fit(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
        seen: list[dict[str, Any]] = []
        real_fit = _engine.fit

        def recording_fit(*args: Any, **kwargs: Any) -> FitOutput:
            seen.append(kwargs)
            return real_fit(*args, **kwargs)

        monkeypatch.setattr(_engine, "fit", recording_fit)
        return seen

    def test_values(self) -> None:
        f = EmeansFitter(model_path="m.npz", k=2)
        assert f.nepochs is None
        assert f.gpu_threshold == 1e7
        assert f.init == "sample"

    def test_passed_to_fit(self, tmp_path: Path, make_docs: MakeDocs, monkeypatch: pytest.MonkeyPatch) -> None:
        seen = self._recorded_fit(monkeypatch)
        EmeansFitter(model_path=str(tmp_path / "m.npz"), k=4, device="cpu").run(documents=make_docs(40))
        assert seen[0]["nepochs"] is None
        assert seen[0]["gpu_threshold"] == 1e7
        assert seen[0]["init"] == "sample"

    def test_small_fit_runs_20_passes(self, tmp_path: Path, make_docs: MakeDocs) -> None:
        path = str(tmp_path / "m.npz")
        stats = EmeansFitter(model_path=path, k=4, device="cpu").run(documents=make_docs(40))["stats"]
        meta = load_model(path).metadata
        assert stats["nepochs"] == meta["nepochs"] == 20.0
        assert type(stats["nepochs"]) is type(meta["nepochs"]) is float

    def test_pipeline_saved_by_0_1_x_keeps_its_values(self) -> None:
        data = EmeansFitter(model_path="m.npz", k=2, nepochs=5.0, gpu_threshold=1e10).to_dict()
        del data["init_parameters"]["init"]  # 0.1.x had no such parameter and always sampled rows
        restored = EmeansFitter.from_dict(data)
        assert (restored.nepochs, restored.gpu_threshold, restored.init) == (5.0, 1e10, "sample")

    def test_none_survives_the_round_trip(self) -> None:
        data = EmeansFitter(model_path="m.npz", k=2).to_dict()
        assert data["init_parameters"]["nepochs"] is None
        assert EmeansFitter.from_dict(data).nepochs is None


class TestInitMethod:
    @pytest.mark.parametrize(
        ("init", "used"), [("sample", "sample"), ("k-means++", "k-means++"), ("auto", "k-means++")]
    )
    def test_method_used_is_reported(self, tmp_path: Path, make_docs: MakeDocs, init: str, used: str) -> None:
        stats = make_fitter(tmp_path, init=init, device="cpu").run(documents=make_docs(40))["stats"]
        assert stats["init"] == used
        assert load_model(str(tmp_path / "m.npz")).metadata["init"] == used


class TestRunOverrides:
    def test_run_k_replaces_target_cluster_size(self, tmp_path: Path, make_docs: MakeDocs) -> None:
        f = make_fitter(tmp_path, k=None, target_cluster_size=50)
        assert f.run(documents=make_docs(60), k=3)["stats"]["k"] == 3
        assert f.k is None
        assert f.target_cluster_size == 50

    def test_run_target_cluster_size_replaces_k(self, tmp_path: Path, make_docs: MakeDocs) -> None:
        f = make_fitter(tmp_path, k=3)
        assert f.run(documents=make_docs(40), target_cluster_size=10)["stats"]["k"] == 4
        assert f.k == 3
        assert f.target_cluster_size is None

    def test_run_model_path_override(self, tmp_path: Path, make_docs: MakeDocs) -> None:
        other = str(tmp_path / "other.npz")
        out = make_fitter(tmp_path).run(documents=make_docs(40), model_path=other)
        assert out["model_path"] == other
        assert Path(other).exists()
        assert not (tmp_path / "m.npz").exists()

    def test_run_invalid_override(self, tmp_path: Path, make_docs: MakeDocs) -> None:
        with pytest.raises(ValueError):
            make_fitter(tmp_path).run(documents=make_docs(40), k=0)


class TestKResolution:
    @pytest.mark.parametrize(("n", "tcs", "expected"), [(100, 40, 2), (10, 50, 1), (5, 1, 5)])
    def test_target_cluster_size(self, tmp_path: Path, make_docs: MakeDocs, n: int, tcs: int, expected: int) -> None:
        f = make_fitter(tmp_path, k=None, target_cluster_size=tcs)
        assert f.run(documents=make_docs(n))["stats"]["k"] == expected


class TestStats:
    def test_keys_and_types(self, tmp_path: Path, make_docs: MakeDocs) -> None:
        stats = make_fitter(tmp_path).run(documents=make_docs(50))["stats"]
        assert set(stats) == STATS_KEYS
        assert len(stats) == 25
        for key, expected in STATS_TYPES.items():
            assert type(stats[key]) is expected, key
        assert stats["fallback_reason"] is None
        assert stats["memory_estimate_bytes"] is None
        assert stats["rung"] is None
        assert stats["fallback_code"] is None
        assert stats["engine"].startswith("faiss-cpu")
        assert stats["backend"] == "cpu"
        assert stats["device_name"] == "cpu"
        assert stats["precision_used"] == "fp32"
        assert stats["emeans_source"] == f"faiss-cpu {faiss.__version__}"
        assert stats["assignment_backend"] == "faiss"
        assert stats["k"] == 4
        assert stats["d"] == 16
        assert stats["n_documents"] == 50
        assert stats["n_skipped"] == 0

    def test_n_train_subsample(self, tmp_path: Path, make_docs: MakeDocs) -> None:
        stats = make_fitter(tmp_path, max_points_per_centroid=5).run(documents=make_docs(100))["stats"]
        assert stats["n_train"] == 20

    def test_n_train_default(self, tmp_path: Path, make_docs: MakeDocs) -> None:
        assert make_fitter(tmp_path).run(documents=make_docs(100))["stats"]["n_train"] == 100

    def test_metadata_matches_stats(self, tmp_path: Path, make_docs: MakeDocs) -> None:
        f = make_fitter(tmp_path, max_points_per_centroid=5)
        stats = f.run(documents=make_docs(100))["stats"]
        meta = load_model(str(tmp_path / "m.npz")).metadata
        assert set(meta) == set(METADATA_KEYS)
        assert meta["backend"] == "cpu"
        assert meta["precision_used"] == "fp32"
        assert meta["spherical"] is True
        assert meta["n_train"] == stats["n_train"]
        assert meta["nepochs"] == 2.0
        assert meta["seed"] == 1234

    def test_info_log_names_backend(
        self, tmp_path: Path, make_docs: MakeDocs, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.INFO):
            make_fitter(tmp_path).run(documents=make_docs(40))
        infos = [r for r in caplog.records if r.levelname == "INFO" and r.name == fitter.__name__]
        assert len(infos) == 1
        assert "cpu" in infos[0].getMessage()


class TestEmbeddings:
    def test_skipped_documents(self, tmp_path: Path, make_docs: MakeDocs, caplog: pytest.LogCaptureFixture) -> None:
        docs = make_docs(50)
        for i in range(3):
            set_embedding(docs, i, None)
        with caplog.at_level(logging.DEBUG):
            stats = make_fitter(tmp_path).run(documents=docs)["stats"]
        assert (stats["n_documents"], stats["n_skipped"]) == (50, 3)
        warnings = warnings_in(caplog)
        assert len(warnings) == 1
        assert "3" in warnings[0].getMessage()

    def test_mixed_dimensions(self, tmp_path: Path, make_docs: MakeDocs) -> None:
        docs = make_docs(20)
        set_embedding(docs, 5, [0.1] * 7)
        with pytest.raises(ValueError) as info:
            make_fitter(tmp_path).run(documents=docs)
        msg = str(info.value)
        assert docs[5].id in msg
        assert "7" in msg
        assert "16" in msg

    @pytest.mark.parametrize("spherical", [True, False])
    def test_empty_embedding_keeps_existing_model(self, tmp_path: Path, make_docs: MakeDocs, spherical: bool) -> None:
        target = tmp_path / "m.npz"
        make_fitter(tmp_path, spherical=spherical).run(documents=make_docs(20))
        good = target.read_bytes()
        docs = [Document(content=f"doc {i}", embedding=[]) for i in range(20)]
        with pytest.raises(ValueError, match=f"Embedding of document {docs[0].id} is empty"):
            make_fitter(tmp_path, spherical=spherical, overwrite=True).run(documents=docs)
        assert target.read_bytes() == good

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), 1e39])
    def test_non_finite(self, tmp_path: Path, make_docs: MakeDocs, bad: float) -> None:
        docs = make_docs(20)
        set_embedding(docs, 2, [bad, *(docs[2].embedding or [])[1:]])
        with pytest.raises(ValueError, match=docs[2].id):
            make_fitter(tmp_path).run(documents=docs)

    def test_out_of_float32_range_has_own_message(self, tmp_path: Path, make_docs: MakeDocs) -> None:
        docs = make_docs(20)
        set_embedding(docs, 2, [1e39, *(docs[2].embedding or [])[1:]])
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            with pytest.raises(ValueError, match="outside the float32 range") as info:
                make_fitter(tmp_path).run(documents=docs)
        assert docs[2].id in str(info.value)
        assert "NaN" not in str(info.value)

    def test_spherical_zero_vector(self, tmp_path: Path, make_docs: MakeDocs) -> None:
        docs = make_docs(20)
        set_embedding(docs, 4, [0.0] * 16)
        with pytest.raises(ValueError, match=docs[4].id):
            make_fitter(tmp_path).run(documents=docs)

    def test_euclidean_zero_vector_ok(self, tmp_path: Path, make_docs: MakeDocs) -> None:
        docs = make_docs(20)
        set_embedding(docs, 4, [0.0] * 16)
        stats = make_fitter(tmp_path, spherical=False).run(documents=docs)["stats"]
        assert stats["spherical"] is False

    def test_single_usable_document(self, tmp_path: Path, make_docs: MakeDocs) -> None:
        with pytest.raises(ValueError, match="2"):
            make_fitter(tmp_path, k=1).run(documents=make_docs(1))

    def test_k_larger_than_usable(self, tmp_path: Path, make_docs: MakeDocs) -> None:
        docs = make_docs(8)
        for i in range(2):
            set_embedding(docs, i, None)
        with pytest.raises(ValueError) as info:
            make_fitter(tmp_path, k=10).run(documents=docs)
        assert "10" in str(info.value)
        assert "6" in str(info.value)


class TestFiles:
    def test_exists_no_overwrite_before_training(
        self, tmp_path: Path, make_docs: MakeDocs, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "m.npz"
        path.write_bytes(b"precious")

        def spy(*_args: object, **_kwargs: object) -> None:
            pytest.fail("fit must not be called")

        monkeypatch.setattr(_engine, "fit", spy)
        with pytest.raises(FileExistsError):
            make_fitter(tmp_path).run(documents=make_docs(40))
        assert path.read_bytes() == b"precious"

    def test_overwrite(self, tmp_path: Path, make_docs: MakeDocs) -> None:
        make_fitter(tmp_path).run(documents=make_docs(40))
        make_fitter(tmp_path, k=2, overwrite=True).run(documents=make_docs(40))
        assert load_model(str(tmp_path / "m.npz")).k == 2

    def test_directory_at_model_path_fails_before_training(
        self, tmp_path: Path, make_docs: MakeDocs, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def spy(*_args: object, **_kwargs: object) -> None:
            pytest.fail("fit must not be called")

        monkeypatch.setattr(_engine, "fit", spy)
        target = tmp_path / "a_dir"
        target.mkdir()
        with pytest.raises(IsADirectoryError, match="a_dir"):
            make_fitter(tmp_path, model_path=str(target), overwrite=True).run(documents=make_docs(40))
        with pytest.raises(FileExistsError):
            make_fitter(tmp_path, model_path=str(target)).run(documents=make_docs(40))

    def test_missing_parent_directory(
        self, tmp_path: Path, make_docs: MakeDocs, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def spy(*_args: object, **_kwargs: object) -> None:
            pytest.fail("fit must not be called")

        monkeypatch.setattr(_engine, "fit", spy)
        target = tmp_path / "no_such_dir" / "m.npz"
        with pytest.raises(FileNotFoundError, match="no_such_dir"):
            make_fitter(tmp_path, model_path=str(target)).run(documents=make_docs(40))

    def test_empty_centroid_writes_nothing(
        self, tmp_path: Path, make_docs: MakeDocs, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real = _engine.fit

        def fake(*args: Any, **kwargs: Any) -> FitOutput:
            result = real(*args, **kwargs)
            centroids = result.centroids.copy()
            centroids[1] = 0
            return dataclasses.replace(result, centroids=centroids)

        monkeypatch.setattr(_engine, "fit", fake)
        with pytest.raises(ValueError, match="1 empty centroids"):
            make_fitter(tmp_path).run(documents=make_docs(40))
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.parametrize("spherical", [True, False])
    @pytest.mark.parametrize("bad", [float("nan"), float("inf")])
    def test_non_finite_centroid_keeps_existing_model(
        self, tmp_path: Path, make_docs: MakeDocs, monkeypatch: pytest.MonkeyPatch, spherical: bool, bad: float
    ) -> None:
        docs = make_docs(40)
        target = tmp_path / "m.npz"
        make_fitter(tmp_path, spherical=spherical).run(documents=docs)
        good = target.read_bytes()
        real = _engine.fit

        def fake(*args: Any, **kwargs: Any) -> FitOutput:
            result = real(*args, **kwargs)
            centroids = result.centroids.copy()
            centroids[1, 0] = bad
            return dataclasses.replace(result, centroids=centroids)

        monkeypatch.setattr(_engine, "fit", fake)
        with pytest.raises(ValueError, match="1 non-finite centroids"):
            make_fitter(tmp_path, spherical=spherical, overwrite=True).run(documents=docs)
        assert sorted(p.name for p in tmp_path.iterdir()) == ["m.npz"]
        assert target.read_bytes() == good

    def test_non_unit_spherical_centroid_writes_nothing(
        self, tmp_path: Path, make_docs: MakeDocs, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real = _engine.fit

        def fake(*args: Any, **kwargs: Any) -> FitOutput:
            result = real(*args, **kwargs)
            centroids = result.centroids.copy()
            centroids[1] *= 0.9  # not empty, but outside the loader's unit-norm tolerance
            return dataclasses.replace(result, centroids=centroids)

        monkeypatch.setattr(_engine, "fit", fake)
        with pytest.raises(ValueError, match=r"1 spherical centroids .* unit norm"):
            make_fitter(tmp_path).run(documents=make_docs(40))
        assert list(tmp_path.iterdir()) == []


class TestSpherical:
    def test_unit_centroids_and_inputs_untouched(self, tmp_path: Path, make_docs: MakeDocs) -> None:
        docs = make_docs(40, unit=False)
        docs = [dataclasses.replace(d, embedding=[v * 7 for v in d.embedding or []]) for d in docs]
        before = [(d.id, list(d.embedding), dict(d.meta)) for d in docs]  # type: ignore[arg-type]
        out = make_fitter(tmp_path).run(documents=docs)
        assert set(out) == {"model_path", "stats"}
        norms = np.linalg.norm(load_model(out["model_path"]).centroids, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-4)
        assert [(d.id, list(d.embedding), dict(d.meta)) for d in docs] == before  # type: ignore[arg-type]


class TestPrecisionAndDevice:
    @pytest.mark.parametrize("precision", ["bf16", "fp16"])
    def test_unsupported_precision(
        self, tmp_path: Path, make_docs: MakeDocs, caplog: pytest.LogCaptureFixture, precision: str
    ) -> None:
        with caplog.at_level(logging.DEBUG):
            stats = make_fitter(tmp_path, precision=precision).run(documents=make_docs(40))["stats"]
        assert stats["precision_used"] == "fp32"
        assert len(warnings_in(caplog)) == 1

    @pytest.mark.parametrize("precision", ["auto", "fp32"])
    def test_supported_precision(
        self, tmp_path: Path, make_docs: MakeDocs, caplog: pytest.LogCaptureFixture, precision: str
    ) -> None:
        with caplog.at_level(logging.DEBUG):
            make_fitter(tmp_path, precision=precision).run(documents=make_docs(40))
        assert warnings_in(caplog) == []

    def test_auto_above_threshold_falls_back_silently(
        self, tmp_path: Path, make_docs: MakeDocs, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.DEBUG):
            stats = make_fitter(tmp_path, device="auto", gpu_threshold=1).run(documents=make_docs(40))["stats"]
        assert stats["fallback_reason"]
        assert stats["fallback_code"] in {"no_gpu", "no_gpu_backend"}
        assert warnings_in(caplog) == []

    def test_cuda_raises(self, tmp_path: Path, make_docs: MakeDocs) -> None:
        _engine._reset_warnings()
        with pytest.warns(DeprecationWarning), pytest.raises(RuntimeError, match="no usable GPU"):
            make_fitter(tmp_path, device="cuda").run(documents=make_docs(40))
        assert list(tmp_path.iterdir()) == []

    def test_deterministic_cpu(self, tmp_path: Path, make_docs: MakeDocs, caplog: pytest.LogCaptureFixture) -> None:
        docs = make_docs(40)
        with caplog.at_level(logging.DEBUG):
            make_fitter(tmp_path, deterministic=True).run(documents=docs, model_path=str(tmp_path / "a.npz"))
            make_fitter(tmp_path, deterministic=True).run(documents=docs, model_path=str(tmp_path / "b.npz"))
        assert warnings_in(caplog) == []
        np.testing.assert_array_equal(
            load_model(str(tmp_path / "a.npz")).centroids, load_model(str(tmp_path / "b.npz")).centroids
        )


DEVICE_NAMES = ["auto", "cpu", "gpu", "rocm", "cuda"]


class TestDeviceNames:
    @pytest.mark.parametrize("device", DEVICE_NAMES)
    def test_round_trip_keeps_the_string(self, tmp_path: Path, device: str) -> None:
        f = make_fitter(tmp_path, device=device)
        assert f.device == device
        data = f.to_dict()
        assert data["init_parameters"]["device"] == device
        assert EmeansFitter.from_dict(data).device == device

    def test_invalid_device(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="device must be one of"):
            make_fitter(tmp_path, device="tpu")

    def test_cuda_is_handed_to_core_as_gpu(
        self, tmp_path: Path, make_docs: MakeDocs, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _engine._reset_warnings()
        seen: dict[str, Any] = {}
        real_fit = _engine.fit

        def fake_select(**kwargs: Any) -> Backend:
            seen["select"] = kwargs["device"]
            return Backend(name="cpu", device_name="cpu")

        def fake_fit(*args: Any, **kwargs: Any) -> FitOutput:
            seen["fit"] = kwargs["device"]
            return real_fit(*args, **{**kwargs, "device": "cpu"})

        monkeypatch.setattr(fitter, "select_backend", fake_select)
        monkeypatch.setattr(_engine, "fit", fake_fit)
        with pytest.warns(DeprecationWarning, match="device='cuda' is deprecated"):
            make_fitter(tmp_path, device="cuda").run(documents=make_docs(40))
        assert seen == {"select": "gpu", "fit": "gpu"}


def _wrapped_fit(monkeypatch: pytest.MonkeyPatch, **info_overrides: Any) -> None:
    real_fit = _engine.fit

    def fake_fit(*args: Any, **kwargs: Any) -> FitOutput:
        out = real_fit(*args, **kwargs)
        return dataclasses.replace(out, info={**out.info, **info_overrides})

    monkeypatch.setattr(_engine, "fit", fake_fit)


class TestReportedFallback:
    def test_fallback_code_reaches_stats_and_metadata(
        self, tmp_path: Path, make_docs: MakeDocs, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _wrapped_fit(monkeypatch, fallback_code="gpu_error", rung=None, fallback_reason="GPU run failed: boom")
        stats = make_fitter(tmp_path).run(documents=make_docs(40))["stats"]
        meta = load_model(str(tmp_path / "m.npz")).metadata
        assert stats["fallback_code"] == meta["fallback_code"] == "gpu_error"
        assert stats["rung"] is None
        assert meta["rung"] is None
        assert stats["engine"] == meta["engine"]
        assert stats["fallback_reason"] == "GPU run failed: boom"

    def test_selection_note_fills_fallback_reason(
        self, tmp_path: Path, make_docs: MakeDocs, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _wrapped_fit(monkeypatch, selection_note="used the native rung", fallback_reason=None, rung="native")
        stats = make_fitter(tmp_path).run(documents=make_docs(40))["stats"]
        assert stats["fallback_reason"] == "used the native rung"
        assert stats["rung"] == "native"


class TestGpuFitFallback:
    @staticmethod
    def _gpu_fit_raises(monkeypatch: pytest.MonkeyPatch, error: Exception) -> list[str]:
        """Select a fake GPU whose fit raises; return the log of the backends that `fit` was called with."""
        calls: list[str] = []
        real_fit = _engine.fit

        def failing_on_gpu(*args: Any, **kwargs: Any) -> FitOutput:
            calls.append(kwargs["backend"].kind)
            if kwargs["backend"].kind == "gpu":
                raise error
            return real_fit(*args, **kwargs)

        monkeypatch.setattr(fitter, "select_backend", lambda **_kw: Backend("nvidia-auto", "Fake GPU", "auto"))
        monkeypatch.setattr(_engine, "fit", failing_on_gpu)
        return calls

    @pytest.mark.parametrize(
        ("error", "code", "words"),
        [
            (RuntimeError("kernel crashed"), "gpu_error", "kernel crashed"),
            (GpuMemoryError("too big", 3 * 2**30, 2**30), "gpu_memory", "needs about 3.0 GiB"),
        ],
    )
    def test_auto_warns_before_every_cpu_fit(
        self,
        tmp_path: Path,
        make_docs: MakeDocs,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        error: Exception,
        code: str,
        words: str,
    ) -> None:
        calls = self._gpu_fit_raises(monkeypatch, error)
        real_warning = _engine.logger.warning

        def recording_warning(*args: Any, **kwargs: Any) -> None:
            calls.append("warning")
            real_warning(*args, **kwargs)

        monkeypatch.setattr(_engine.logger, "warning", recording_warning)
        component = make_fitter(tmp_path, precision="fp32", overwrite=True)
        for _ in range(2):  # every run, not only the first of the process
            calls.clear()
            caplog.clear()
            with caplog.at_level(logging.WARNING):
                stats = component.run(documents=make_docs(40))["stats"]
            assert calls == ["gpu", "warning", "cpu"]
            assert stats["backend"] == "cpu"
            assert stats["fallback_code"] == load_model(str(tmp_path / "m.npz")).metadata["fallback_code"] == code
            (record,) = warnings_in(caplog)
            assert words in record.getMessage()
            assert stats["fallback_reason"] in record.getMessage()
        assert stats["memory_estimate_bytes"] == (3 * 2**30 if code == "gpu_memory" else None)

    def test_large_auto_init_warns_before_every_cpu_fit(
        self,
        tmp_path: Path,
        make_docs: MakeDocs,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        assert _engine._KMEANS_PP_MAX_WORK == core_backend.KMEANS_PP_MAX_WORK
        # 40 documents and k=4 are then above the limit, as a large corpus is above 1e7
        monkeypatch.setattr(_engine, "_KMEANS_PP_MAX_WORK", 159)
        monkeypatch.setattr(core_backend, "KMEANS_PP_MAX_WORK", 159)
        calls = self._gpu_fit_raises(monkeypatch, RuntimeError("kernel crashed"))
        real_warning = _engine.logger.warning

        def recording_warning(*args: Any, **kwargs: Any) -> None:
            calls.append("warning")
            real_warning(*args, **kwargs)

        monkeypatch.setattr(_engine.logger, "warning", recording_warning)
        component = make_fitter(tmp_path, precision="fp32", init="auto", overwrite=True)
        for _ in range(2):  # every run, not only the first of the process
            calls.clear()
            caplog.clear()
            with caplog.at_level(logging.WARNING):
                stats = component.run(documents=make_docs(40))["stats"]
            assert calls == ["gpu", "warning", "cpu"]
            assert stats["init"] == "sample"
            assert stats["fallback_code"] == "gpu_error"
            assert len(warnings_in(caplog)) == 1

    def test_explicit_gpu_raises(self, tmp_path: Path, make_docs: MakeDocs, monkeypatch: pytest.MonkeyPatch) -> None:
        calls = self._gpu_fit_raises(monkeypatch, RuntimeError("kernel crashed"))
        with pytest.raises(RuntimeError, match="kernel crashed"):
            make_fitter(tmp_path, device="gpu", precision="fp32").run(documents=make_docs(40))
        assert calls == ["gpu"]
        assert list(tmp_path.iterdir()) == []

    def test_core_memory_check_is_strict_without_its_own_fallback(
        self, tmp_path: Path, make_docs: MakeDocs, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def refused(*_args: Any, memory_budget: tuple[float, bool], memory_strict: bool, **_kwargs: Any) -> FitOutput:
            assert memory_budget[1] is False
            assert memory_strict is True
            msg = "over budget"
            raise GpuMemoryError(msg, 2, 1)

        monkeypatch.setattr(fitter, "select_backend", lambda **_kw: Backend("nvidia-auto", "Fake GPU", "auto"))
        monkeypatch.setattr(core_backend, "_fit_gpu", refused)
        stats = make_fitter(tmp_path, precision="fp32").run(documents=make_docs(40))["stats"]
        assert stats["fallback_code"] == "gpu_memory"


class TestGpuFitFallbackWithSeeding:
    @staticmethod
    def _gpu(monkeypatch: pytest.MonkeyPatch) -> list[int]:
        """Select a fake GPU that seeds and then fails; return a log with one entry per seeding run."""
        seedings: list[int] = []
        real_seeding = core_backend.kmeans_plusplus

        def counting(x: np.ndarray, k: int, seed: int) -> np.ndarray:
            seedings.append(seed)
            return real_seeding(x, k, seed)

        def failing_after_seeding(*_args: Any, seeds: Callable[[], Any], **_kwargs: Any) -> FitOutput:
            try:
                seeds()
            except Exception as error:
                raise core_backend._SeedingFailed(error) from error
            msg = "kernel crashed"
            raise RuntimeError(msg)

        monkeypatch.setattr(fitter, "select_backend", lambda **_kw: Backend("nvidia-auto", "Fake GPU", "auto"))
        monkeypatch.setattr(core_backend, "kmeans_plusplus", counting)
        monkeypatch.setattr(core_backend, "_fit_gpu", failing_after_seeding)
        return seedings

    @pytest.mark.parametrize("init", ["k-means++", "auto"])
    def test_seeds_once_and_warns_on_every_run(
        self,
        tmp_path: Path,
        make_docs: MakeDocs,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        init: str,
    ) -> None:
        seedings = self._gpu(monkeypatch)
        component = make_fitter(tmp_path, precision="fp32", init=init, overwrite=True)
        for _ in range(2):
            seedings.clear()
            caplog.clear()
            with caplog.at_level(logging.WARNING):
                stats = component.run(documents=make_docs(40))["stats"]
            assert len(seedings) == 1
            assert stats["fallback_code"] == "gpu_error"
            ours = [r.getMessage() for r in warnings_in(caplog) if r.name == _engine.__name__]
            assert ours == [stats["fallback_reason"]]

    def test_seeding_error_is_raised_as_it_is(
        self, tmp_path: Path, make_docs: MakeDocs, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        seedings = self._gpu(monkeypatch)
        with caplog.at_level(logging.WARNING), pytest.raises(ValueError, match="non-negative"):
            make_fitter(tmp_path, precision="fp32", init="k-means++", seed=-1).run(documents=make_docs(40))
        assert len(seedings) == 1
        assert warnings_in(caplog) == []


class TestNoExtraAssignmentPass:
    @pytest.mark.parametrize(
        ("kwargs", "labels"),
        [
            ({}, "train"),
            ({"nepochs": None}, "train"),
            ({"nepochs": 1}, "train"),
            ({"nepochs": 0.5}, "fp32"),
            ({"max_points_per_centroid": 5}, "fp32"),
            ({"max_points_per_centroid": 10}, "train"),  # 4 x 10 covers all 40 rows
        ],
    )
    def test_labels_mode(
        self,
        tmp_path: Path,
        make_docs: MakeDocs,
        monkeypatch: pytest.MonkeyPatch,
        kwargs: dict[str, Any],
        labels: str,
    ) -> None:
        seen: list[str] = []
        real_fit = _engine.fit

        def recording_fit(*args: Any, **kw: Any) -> FitOutput:
            seen.append(kw["labels"])
            return real_fit(*args, **kw)

        monkeypatch.setattr(_engine, "fit", recording_fit)
        make_fitter(tmp_path, device="cpu", **kwargs).run(documents=make_docs(40))
        assert seen == [labels]


class TestFitLogHint:
    @staticmethod
    def _fitted_message(caplog: pytest.LogCaptureFixture) -> str:
        (record,) = [r for r in caplog.records if r.getMessage().startswith("Fitted e-means on the")]
        return record.getMessage()

    def test_line_ends_with_the_hint(
        self,
        tmp_path: Path,
        make_docs: MakeDocs,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        monkeypatch.setattr(fitter, "backend_hint", lambda _out: "(pip install emeans-rocm for Triton kernels)")
        with caplog.at_level(logging.INFO):
            make_fitter(tmp_path).run(documents=make_docs(40))
        assert self._fitted_message(caplog).endswith("s (pip install emeans-rocm for Triton kernels)")

    def test_line_has_no_trailing_text_without_a_hint(
        self,
        tmp_path: Path,
        make_docs: MakeDocs,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        monkeypatch.setattr(fitter, "backend_hint", lambda _out: None)
        with caplog.at_level(logging.INFO):
            make_fitter(tmp_path).run(documents=make_docs(40))
        message = self._fitted_message(caplog)
        assert message.endswith("s")
        assert "pip install" not in message


class TestPrecisionResolution:
    def test_explicit_unsupported_precision_warns_once(
        self, tmp_path: Path, make_docs: MakeDocs, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.DEBUG):
            stats = make_fitter(tmp_path, precision="bf16").run(documents=make_docs(40))["stats"]
        assert stats["precision_used"] == "fp32"
        assert len(warnings_in(caplog)) == 1

    def test_auto_does_not_warn(self, tmp_path: Path, make_docs: MakeDocs, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.DEBUG):
            stats = make_fitter(tmp_path, precision="auto").run(documents=make_docs(40))["stats"]
        assert stats["precision_used"] == "fp32"
        assert warnings_in(caplog) == []

    @pytest.mark.parametrize("device", ["auto", "gpu"])
    def test_precision_that_fails_its_probe_trains_in_fp32_on_the_gpu(
        self,
        tmp_path: Path,
        make_docs: MakeDocs,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        device: str,
    ) -> None:
        class NoBf16(Backend):
            """A GPU rung whose static table lists bf16, but whose bf16 kernel fails the probe."""

            def supported_precisions(self, *, spherical: bool = True, probe: bool = False) -> tuple[str, ...]:  # noqa: ARG002
                return ("fp32",) if probe else ("fp32", "bf16")

        backend = NoBf16("nvidia-auto", "Fake GPU", "auto")
        seen: list[tuple[Any, str]] = []
        real_fit = _engine.fit

        def fake_fit(*args: Any, **kwargs: Any) -> FitOutput:
            seen.append((kwargs["backend"], kwargs["precision"]))
            return real_fit(*args, **{**kwargs, "device": "cpu", "backend": None})

        monkeypatch.setattr(fitter, "select_backend", lambda **_kw: backend)
        monkeypatch.setattr(_engine, "fit", fake_fit)
        with caplog.at_level(logging.WARNING):
            make_fitter(tmp_path, device=device, precision="bf16").run(documents=make_docs(40))
        assert seen == [(backend, "fp32")]
        (warning,) = warnings_in(caplog)
        assert warning.getMessage().startswith("precision 'bf16' did not pass its probe on the nvidia-auto backend")
