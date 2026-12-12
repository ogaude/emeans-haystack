# SPDX-FileCopyrightText: 2026-present ogaude <ogaude.code@proton.me>
#
# SPDX-License-Identifier: Apache-2.0

"""
Parity with the 0.1.3 components.

The golden data was produced by the 0.1.3 components (`fixtures/make_golden_0_1_3.py`) with faiss on one thread.
This test pins faiss to one thread too, so centroids and cluster ids must be bit-identical (fit and assignment
parity). Scores may differ in the last digits: the processor and the number of threads can change the rounding of a
product, so they are compared within 1e-6. Models written by 0.1.3 must also load and give the same cluster ids.

New fits and scores are compared only with the faiss and numpy versions of the recording: another version can train
different centroids from the same seed, and 0.1.3 itself does so with faiss 1.16.0 and numpy 2.0.2. The cluster ids
and ranking that a saved 0.1.3 model gives are compared with every version.
"""

import json
import math
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import pytest
from haystack import Document

from haystack_integrations.components.preprocessors.emeans import EmeansDocumentClusterer, EmeansFitter
from haystack_integrations.components.rankers.emeans import EmeansClusterRanker

FIXTURES = Path(__file__).parent / "fixtures"
GOLDEN_PATH = FIXTURES / "golden_0_1_3.npz"

with np.load(GOLDEN_PATH, allow_pickle=False) as _golden_file:
    GOLDEN: dict[str, np.ndarray] = {key: _golden_file[key] for key in _golden_file.files}
META: dict[str, Any] = json.loads(str(GOLDEN["meta_json"]))

recorded_versions_only = pytest.mark.skipif(
    faiss.__version__ != META["faiss_version"] or np.__version__ != META["numpy_version"],
    reason=(
        f"exact values were recorded with faiss {META['faiss_version']} and numpy {META['numpy_version']}; "
        f"this environment has faiss {faiss.__version__} and numpy {np.__version__}"
    ),
)

CONFIGS = sorted(META["configs"])


@pytest.fixture(scope="module", autouse=True)
def single_thread() -> Iterator[None]:
    previous = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(1)
    yield
    faiss.omp_set_num_threads(previous)


def _documents(name: str) -> list[Document]:
    embeddings = GOLDEN[f"{name}__embeddings"]
    scores = GOLDEN[f"{name}__scores_input"]
    return [
        Document(id=f"d{i}", content=str(i), embedding=row.tolist(), score=float(scores[i]))
        for i, row in enumerate(embeddings)
    ]


def _fit_params(name: str) -> dict[str, Any]:
    """The recorded parameters, with the 0.1.3 defaults written out where a later version changed them."""
    return {"nepochs": 5.0, "init": "sample", **META["configs"][name]["params"]}


def _score_key(name: str) -> str:
    return "cluster_similarity" if META["configs"][name]["params"]["spherical"] else "cluster_distance"


def _assign(name: str, model_path: Path) -> tuple[np.ndarray, np.ndarray, list[Document]]:
    clusterer = EmeansDocumentClusterer(model_path=str(model_path), return_distance=True)
    docs = clusterer.run(_documents(name))["documents"]
    cluster_ids = np.array([doc.meta["cluster_id"] for doc in docs], dtype=np.int64)
    scores = np.array([doc.meta[_score_key(name)] for doc in docs], dtype=np.float64)
    return cluster_ids, scores, docs


def _assert_same_scores(name: str, scores: np.ndarray) -> None:
    np.testing.assert_allclose(scores, GOLDEN[f"{name}__scores"], rtol=1e-6, atol=1e-6)


def _same_value(actual: object, expected: object) -> bool:
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, float) and math.isnan(expected):
        return isinstance(actual, float) and math.isnan(actual)
    return actual == expected


@recorded_versions_only
@pytest.mark.parametrize("name", CONFIGS)
def test_fit_matches_0_1_3(name: str, tmp_path: Path) -> None:
    model_path = tmp_path / "model.npz"
    fit_out = EmeansFitter(model_path=str(model_path), overwrite=True, **_fit_params(name)).run(_documents(name))

    with np.load(model_path, allow_pickle=False) as model:
        centroids = model["centroids"]
        metadata = json.loads(str(model["metadata"]))
    assert centroids.dtype == np.float32
    assert np.array_equal(centroids, GOLDEN[f"{name}__centroids"])

    for key, expected in META["configs"][name]["stats"].items():
        assert key in fit_out["stats"], key
        assert _same_value(fit_out["stats"][key], expected), (key, fit_out["stats"][key], expected)
    for key, expected in META["configs"][name]["metadata"].items():
        assert key in metadata, key
        assert _same_value(metadata[key], expected), (key, metadata[key], expected)


@recorded_versions_only
@pytest.mark.parametrize("name", CONFIGS)
def test_clusterer_matches_0_1_3(name: str, tmp_path: Path) -> None:
    model_path = tmp_path / "model.npz"
    EmeansFitter(model_path=str(model_path), overwrite=True, **_fit_params(name)).run(_documents(name))

    cluster_ids, scores, _ = _assign(name, model_path)

    assert np.array_equal(cluster_ids, GOLDEN[f"{name}__cluster_ids"])
    _assert_same_scores(name, scores)


@recorded_versions_only
@pytest.mark.parametrize("name", CONFIGS)
def test_0_1_3_model_assigns_the_same(name: str, tmp_path: Path) -> None:
    model_path = tmp_path / "model.npz"
    shutil.copyfile(FIXTURES / f"model_0_1_3_{name}.npz", model_path)

    cluster_ids, scores, docs = _assign(name, model_path)

    assert np.array_equal(cluster_ids, GOLDEN[f"{name}__cluster_ids"])
    _assert_same_scores(name, scores)
    ranked = EmeansClusterRanker(model_path=str(model_path), top_k=None).run(docs)["documents"]
    assert [doc.id for doc in ranked] == META["configs"][name]["ranker_ids"]


@pytest.mark.parametrize("name", CONFIGS)
def test_0_1_3_model_cluster_ids_on_every_version(name: str, tmp_path: Path) -> None:
    model_path = tmp_path / "model.npz"
    shutil.copyfile(FIXTURES / f"model_0_1_3_{name}.npz", model_path)

    cluster_ids, _, docs = _assign(name, model_path)

    assert np.array_equal(cluster_ids, GOLDEN[f"{name}__cluster_ids"])
    ranked = EmeansClusterRanker(model_path=str(model_path), top_k=None).run(docs)["documents"]
    assert [doc.id for doc in ranked] == META["configs"][name]["ranker_ids"]
