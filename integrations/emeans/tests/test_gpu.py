# SPDX-FileCopyrightText: 2026-present ogaude <ogaude.code@proton.me>
#
# SPDX-License-Identifier: Apache-2.0

"""
End-to-end fits on a real GPU (local only; needs PyTorch with a visible GPU, otherwise every test skips).

emeans-core owns backend selection, probing, memory preflight and fallbacks, and tests them itself. These tests
check what the components make of it on hardware: the device names, the fit report, the precision rules, the
GPU/CPU agreement of cluster assignment and parity with the 0.1.3 components on a GPU golden baseline.

Some tests depend on the engine in use: `emeans_core.backend_info()["emeans_rocm_usable"]` tells the fork
environment (emeans-rocm installed and in its supported range) from the stock one (faiss-cpu's e-means on PyTorch).
The 0.1.3 GPU parity tests skip unless `fixtures/golden_0_1_3_gpu.npz` (and `..._gpu_bf16.npz`) exist and were
recorded on this very environment.
"""

import json
import logging
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import emeans_core
import numpy as np
import pytest
from haystack import Document

from haystack_integrations.components.preprocessors.emeans import EmeansDocumentClusterer, EmeansFitter, _engine
from haystack_integrations.components.preprocessors.emeans import clusterer as clusterer_module
from haystack_integrations.components.preprocessors.emeans._model import UNIT_NORM_TOLERANCE, load_model

torch = pytest.importorskip("torch")

pytestmark = [
    pytest.mark.integration,
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU visible to PyTorch"),
]

MakeDocs = Callable[..., list[Document]]

FIXTURES = Path(__file__).parent / "fixtures"
ARI_FLOOR = 0.9


def _fitter(tmp_path: Path, **kwargs: Any) -> EmeansFitter:
    params: dict[str, Any] = {"model_path": str(tmp_path / "m.npz"), "k": 16, "nepochs": 2.0, "device": "gpu"}
    params.update(kwargs)
    return EmeansFitter(**params)


def _fork_env() -> bool:
    return bool(emeans_core.backend_info()["emeans_rocm_usable"])


def _require_rocm() -> None:
    if torch.version.hip is None:
        pytest.skip("needs a ROCm PyTorch")


def _require_stock_amd() -> None:
    _require_rocm()
    if _fork_env():
        pytest.skip("needs stock faiss-cpu e-means (emeans-rocm usable)")


def _require_fork_amd() -> None:
    _require_rocm()
    if not _fork_env():
        pytest.skip("needs a usable emeans-rocm")


def _warnings(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.levelname == "WARNING"]


def test_fit_gpu_reports_the_gpu_engine(tmp_path: Path, make_docs: MakeDocs, caplog: pytest.LogCaptureFixture) -> None:
    docs = make_docs(2000, d=64, n_clusters=16)
    with caplog.at_level(logging.DEBUG):
        result = _fitter(tmp_path).run(documents=docs)
    stats = result["stats"]
    assert stats["backend"].startswith("gpu-")
    assert stats["rung"] is not None
    assert stats["engine"]
    assert stats["device_name"] == torch.cuda.get_device_name(0)
    assert stats["fallback_reason"] is None
    expected_source = "emeans-rocm" if _fork_env() else "faiss-cpu"
    assert stats["emeans_source"].startswith(expected_source)
    metadata = load_model(result["model_path"]).metadata
    assert metadata["backend"] == stats["backend"]
    assert metadata["rung"] == stats["rung"]
    infos = [r for r in caplog.records if r.levelname == "INFO" and r.name.endswith("fitter")]
    assert len(infos) == 1
    assert stats["backend"] in infos[0].getMessage()


def test_fit_rocm_device_on_amd(tmp_path: Path, make_docs: MakeDocs) -> None:
    _require_rocm()
    stats = _fitter(tmp_path, device="rocm").run(documents=make_docs(2000, d=64, n_clusters=16))["stats"]
    assert stats["backend"].startswith("gpu-")
    assert stats["rung"] is not None
    assert stats["engine"]
    assert stats["fallback_reason"] is None


def test_auto_above_threshold_uses_gpu(tmp_path: Path, make_docs: MakeDocs) -> None:
    fitter = _fitter(tmp_path, device="auto", gpu_threshold=1)
    stats = fitter.run(documents=make_docs(2000, d=64, n_clusters=16))["stats"]
    assert stats["backend"].startswith("gpu-")
    assert stats["fallback_reason"] is None


def test_spherical_centroids_unit_norm_on_gpu(tmp_path: Path, make_docs: MakeDocs) -> None:
    result = _fitter(tmp_path).run(documents=make_docs(2000, d=64, n_clusters=16))
    centroids = load_model(result["model_path"]).centroids
    norms = np.linalg.norm(centroids, axis=1)
    assert np.all(np.abs(norms - 1.0) <= UNIT_NORM_TOLERANCE)


def test_deterministic_repeats(tmp_path: Path, make_docs: MakeDocs) -> None:
    docs = make_docs(2000, d=64, n_clusters=16)
    runs = []
    for name in ("a", "b"):
        result = _fitter(tmp_path, model_path=str(tmp_path / f"{name}.npz"), deterministic=True, seed=3).run(
            documents=docs
        )
        runs.append(load_model(result["model_path"]).centroids)
    assert np.array_equal(runs[0], runs[1])


def test_cuda_alias_has_no_future_warning(tmp_path: Path, make_docs: MakeDocs) -> None:
    _engine._reset_warnings()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        stats = _fitter(tmp_path, device="cuda").run(documents=make_docs(2000, d=64, n_clusters=16))["stats"]
    assert stats["backend"].startswith("gpu-")
    assert len([w for w in caught if issubclass(w.category, DeprecationWarning)]) == 1
    assert [w for w in caught if issubclass(w.category, FutureWarning)] == []


def test_explicit_bf16_on_native_degrades_once(
    tmp_path: Path, make_docs: MakeDocs, caplog: pytest.LogCaptureFixture
) -> None:
    _require_stock_amd()
    docs = make_docs(2000, d=64, n_clusters=16)
    with caplog.at_level(logging.DEBUG):
        stats = _fitter(tmp_path, precision="bf16").run(documents=docs)["stats"]
    assert stats["precision_used"] == "fp32"
    assert len(_warnings(caplog)) == 1


def test_stock_amd_auto_is_silent_fp32(tmp_path: Path, make_docs: MakeDocs, caplog: pytest.LogCaptureFixture) -> None:
    _require_stock_amd()
    with caplog.at_level(logging.DEBUG):
        stats = _fitter(tmp_path, precision="auto").run(documents=make_docs(2000, d=64, n_clusters=16))["stats"]
    assert stats["precision_used"] == "fp32"
    assert _warnings(caplog) == []


@pytest.mark.parametrize("precision", ["bf16", "fp16"])
def test_fork_reduced_precision_trains_in_that_precision(
    tmp_path: Path, make_docs: MakeDocs, caplog: pytest.LogCaptureFixture, precision: str
) -> None:
    _require_fork_amd()
    with caplog.at_level(logging.DEBUG):
        stats = _fitter(tmp_path, precision=precision).run(documents=make_docs(2000, d=64, n_clusters=16))["stats"]
    assert stats["precision_used"] == precision
    assert stats["emeans_source"].startswith("emeans-rocm")
    assert _warnings(caplog) == []


def test_fork_auto_picks_bf16_only_when_supported(tmp_path: Path, make_docs: MakeDocs) -> None:
    _require_fork_amd()
    backend = emeans_core.select_backend(device="gpu", n=2000, k=16, gpu_threshold=0)
    supported = backend.supported_precisions(spherical=True, probe=True)
    stats = _fitter(tmp_path, precision="auto").run(documents=make_docs(2000, d=64, n_clusters=16))["stats"]
    assert stats["precision_used"] == ("bf16" if "bf16" in supported else "fp32")


def test_fp16_out_of_range_embeddings_train_in_fp32(
    tmp_path: Path, make_docs: MakeDocs, caplog: pytest.LogCaptureFixture
) -> None:
    _require_fork_amd()
    docs = make_docs(2000, d=64, n_clusters=16, unit=False)
    docs = [Document(content=d.content, embedding=[v * 1e5 for v in d.embedding or []]) for d in docs]
    with caplog.at_level(logging.DEBUG):
        stats = _fitter(tmp_path, precision="fp16", spherical=False).run(documents=docs)["stats"]
    assert stats["precision_used"] == "fp32"
    assert any("fp16" in r.getMessage() for r in _warnings(caplog))
    assert np.isfinite(load_model(str(tmp_path / "m.npz")).centroids).all()


@pytest.mark.parametrize("spherical", [True, False])
def test_gpu_assignment_matches_cpu(tmp_path: Path, make_docs: MakeDocs, *, spherical: bool) -> None:
    docs = make_docs(4000, d=64, n_clusters=16, unit=spherical)
    model = str(tmp_path / "m.npz")
    EmeansFitter(model_path=model, k=16, nepochs=2.0, spherical=spherical, device="cpu").run(documents=docs)
    outs = {}
    for device in ("gpu", "cpu"):
        comp = EmeansDocumentClusterer(model_path=model, device=device, return_distance=True, batch_size=1000)
        outs[device] = comp.run(documents=docs)["documents"]
    key = "cluster_similarity" if spherical else "cluster_distance"
    assert [d.meta["cluster_id"] for d in outs["gpu"]] == [d.meta["cluster_id"] for d in outs["cpu"]]
    diff = max(abs(a.meta[key] - b.meta[key]) for a, b in zip(outs["gpu"], outs["cpu"], strict=True))
    assert diff <= 1e-4


def test_clusterer_auto_above_threshold_uses_gpu(
    tmp_path: Path, make_docs: MakeDocs, monkeypatch: pytest.MonkeyPatch
) -> None:
    docs = make_docs(2000, d=64, n_clusters=16)
    model = str(tmp_path / "m.npz")
    EmeansFitter(model_path=model, k=16, nepochs=2.0, device="cpu").run(documents=docs)
    chosen: list[str] = []
    real = clusterer_module.select_backend

    def recording(**kwargs: Any) -> Any:
        backend = real(**kwargs)
        chosen.append(backend.kind)
        return backend

    monkeypatch.setattr(clusterer_module, "select_backend", recording)
    EmeansDocumentClusterer(model_path=model, device="auto", gpu_threshold=1).run(documents=docs)
    assert chosen
    assert chosen[-1] == "gpu"


def test_memory_estimate_is_recorded_with_emeans_rocm_only(tmp_path: Path, make_docs: MakeDocs) -> None:
    stats = _fitter(tmp_path).run(documents=make_docs(2000, d=64, n_clusters=16))["stats"]
    assert stats["backend"].startswith("gpu-")
    if _fork_env():
        assert isinstance(stats["memory_estimate_bytes"], int)
        assert stats["memory_estimate_bytes"] > 0
    else:
        assert stats["memory_estimate_bytes"] is None


def test_fit_init_centroids_on_gpu() -> None:
    x = np.random.default_rng(0).normal(size=(2000, 32)).astype(np.float32)
    kwargs: dict[str, Any] = {
        "spherical": False,
        "device": "gpu",
        "nepochs": 2.0,
        "seed": 1,
        "precision": "fp32",
        "deterministic": True,
        "gpu_threshold": 0,
    }
    first = emeans_core.fit(x, 16, _init_centroids=x[:16].copy(), **kwargs).centroids
    again = emeans_core.fit(x, 16, _init_centroids=x[:16].copy(), **kwargs).centroids
    other = emeans_core.fit(x, 16, _init_centroids=x[100:116].copy(), **kwargs).centroids
    assert first.dtype == np.float32
    assert first.shape == (16, 32)
    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first, other)


def _load_golden(name: str) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    path = FIXTURES / name
    if not path.is_file():
        pytest.skip(f"no GPU golden baseline at {path.name}")
    with np.load(path, allow_pickle=False) as file:
        arrays = {key: file[key] for key in file.files}
    meta = json.loads(str(arrays["meta_json"]))
    import faiss  # noqa: PLC0415

    if faiss.__version__ != meta["faiss_version"] or np.__version__ != meta["numpy_version"]:
        pytest.skip(
            f"{name} was recorded with faiss {meta['faiss_version']} and numpy {meta['numpy_version']}; "
            f"this environment has faiss {faiss.__version__} and numpy {np.__version__}"
        )
    expected = meta["emeans_source"]
    here = emeans_core.backend_info()
    actual = "emeans-rocm" if here["emeans_rocm_usable"] else "faiss-cpu"
    if not str(expected).startswith(actual):
        pytest.skip(f"{name} was recorded with {expected}; this environment uses the {actual} engine")
    return arrays, meta


def _golden_documents(arrays: dict[str, np.ndarray], name: str) -> list[Document]:
    embeddings = arrays[f"{name}__embeddings"]
    scores = arrays[f"{name}__scores_input"]
    return [
        Document(id=f"d{i}", content=str(i), embedding=row.tolist(), score=float(scores[i]))
        for i, row in enumerate(embeddings)
    ]


def _same_device(meta: dict[str, Any], name: str) -> None:
    recorded = meta["configs"][name]["stats"]["device_name"]
    if recorded != torch.cuda.get_device_name(0):
        pytest.skip(f"recorded on {recorded}, this GPU is {torch.cuda.get_device_name(0)}")


def _adjusted_rand_index(a: np.ndarray, b: np.ndarray) -> float:
    _, a_inv = np.unique(a, return_inverse=True)
    _, b_inv = np.unique(b, return_inverse=True)
    table = np.zeros((a_inv.max() + 1, b_inv.max() + 1), dtype=np.int64)
    np.add.at(table, (a_inv, b_inv), 1)
    n = int(table.sum())

    def pairs(values: np.ndarray) -> float:
        return float((values * (values - 1) // 2).sum())

    sum_cells = pairs(table.ravel())
    sum_rows = pairs(table.sum(axis=1))
    sum_cols = pairs(table.sum(axis=0))
    total = n * (n - 1) / 2
    expected = sum_rows * sum_cols / total
    maximum = (sum_rows + sum_cols) / 2
    if maximum == expected:
        return 1.0
    return (sum_cells - expected) / (maximum - expected)


def _fit_and_assign(
    arrays: dict[str, np.ndarray], meta: dict[str, Any], name: str, tmp_path: Path, precision: str
) -> tuple[np.ndarray, np.ndarray]:
    docs = _golden_documents(arrays, name)
    model_path = tmp_path / f"{name}_{precision}.npz"
    EmeansFitter(
        model_path=str(model_path),
        overwrite=True,
        device="gpu",
        precision=precision,
        deterministic=True,
        # The 0.1.3 defaults, written out where a later version changed them.
        **{"nepochs": 5.0, "init": "sample", **meta["configs"][name]["params"]},
    ).run(docs)
    centroids = load_model(str(model_path)).centroids
    assigned = EmeansDocumentClusterer(model_path=str(model_path), device="gpu").run(docs)["documents"]
    return centroids, np.array([d.meta["cluster_id"] for d in assigned], dtype=np.int64)


def test_gpu_fp32_matches_0_1_3(tmp_path: Path) -> None:
    import faiss  # noqa: PLC0415

    arrays, meta = _load_golden("golden_0_1_3_gpu.npz")
    previous = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(1)
    try:
        for name in sorted(meta["configs"]):
            _same_device(meta, name)
            centroids, cluster_ids = _fit_and_assign(arrays, meta, name, tmp_path, "fp32")
            assert np.array_equal(centroids, arrays[f"{name}__centroids"]), name
            assert np.array_equal(cluster_ids, arrays[f"{name}__cluster_ids"]), name
    finally:
        faiss.omp_set_num_threads(previous)


def test_gpu_bf16_matches_0_1_3_by_ari(tmp_path: Path) -> None:
    import faiss  # noqa: PLC0415

    arrays, meta = _load_golden("golden_0_1_3_gpu_bf16.npz")
    if not _fork_env():
        pytest.skip("bf16 training needs a usable emeans-rocm")
    previous = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(1)
    try:
        for name in sorted(meta["configs"]):
            _same_device(meta, name)
            _, cluster_ids = _fit_and_assign(arrays, meta, name, tmp_path, "bf16")
            ari = _adjusted_rand_index(cluster_ids, arrays[f"{name}__cluster_ids"])
            print(f"ARI {name}: {ari:.4f}")  # noqa: T201
            assert ari >= ARI_FLOOR, (name, ari)
    finally:
        faiss.omp_set_num_threads(previous)
