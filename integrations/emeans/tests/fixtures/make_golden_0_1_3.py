# SPDX-FileCopyrightText: 2026-present ogaude <ogaude.code@proton.me>
#
# SPDX-License-Identifier: Apache-2.0

"""
Record the golden baseline of the 0.1.3 components.

Run this against the 0.1.3 code (the commit before the switch to emeans-core, or a worktree of the tag
`integrations/emeans-v0.1.3`), from `integrations/emeans`:

    hatch run test:python tests/fixtures/make_golden_0_1_3.py [--out-dir DIR] [--device cuda]
        [--precision fp32] [--deterministic] [--suffix _gpu]

It uses only the public component API, so it runs unchanged at the tag on a GPU machine. faiss is pinned to one
thread so the recorded centroids, cluster ids and scores are reproducible bit for bit.

It writes `golden_0_1_3<suffix>.npz` (arrays plus a `meta_json` entry) and one
`model_0_1_3_<config><suffix>.npz` model file per configuration.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from haystack import Document

from haystack_integrations.components.preprocessors.emeans import EmeansDocumentClusterer, EmeansFitter
from haystack_integrations.components.rankers.emeans import EmeansClusterRanker

CONFIGS: dict[str, dict[str, Any]] = {
    "sph_d32_k8": {"seed": 101, "n": 600, "d": 32, "k": 8, "spherical": True},
    "euc_d16_k6": {"seed": 102, "n": 500, "d": 16, "k": 6, "spherical": False},
    "sph_d2_k4": {"seed": 103, "n": 300, "d": 2, "k": 4, "spherical": True},
    "sph_mppc": {
        "seed": 104,
        "n": 800,
        "d": 24,
        "k": 5,
        "spherical": True,
        "max_points_per_centroid": 64,
        "nepochs": 2.5,
    },
}


def make_data(cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """
    Build clustered Gaussian blobs and one retrieval score per document.

    :param cfg: A configuration from `CONFIGS`.
    :returns: Float32 embeddings of shape `(n, d)` and float64 document scores of shape `(n,)`.
    """
    rng = np.random.default_rng(cfg["seed"])
    n, d, k = cfg["n"], cfg["d"], cfg["k"]
    means = rng.normal(size=(k, d)) * 3.0
    labels = rng.integers(0, k, size=n)
    x = (means[labels] + rng.normal(size=(n, d))).astype(np.float32)
    scores = rng.random(n)
    return x, scores


def make_documents(embeddings: np.ndarray, scores: np.ndarray) -> list[Document]:
    """
    Wrap embeddings and scores into Haystack documents with ids `d0`, `d1`, ...

    :param embeddings: Embeddings of shape `(n, d)`.
    :param scores: One score per document.
    :returns: The documents.
    """
    return [
        Document(id=f"d{i}", content=str(i), embedding=row.tolist(), score=float(scores[i]))
        for i, row in enumerate(embeddings)
    ]


def main() -> None:
    """Fit, assign and rank every configuration, then write the golden file and the model files."""
    import faiss  # noqa: PLC0415

    faiss.omp_set_num_threads(1)

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", default="auto")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--suffix", default="")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    arrays: dict[str, np.ndarray] = {}
    configs_meta: dict[str, Any] = {}
    emeans_source = ""
    for name, cfg in CONFIGS.items():
        embeddings, doc_scores = make_data(cfg)
        documents = make_documents(embeddings, doc_scores)
        params: dict[str, Any] = {"k": cfg["k"], "spherical": cfg["spherical"]}
        for key in ("max_points_per_centroid", "nepochs"):
            if key in cfg:
                params[key] = cfg[key]
        model_path = args.out_dir / f"model_0_1_3_{name}{args.suffix}.npz"
        fitter = EmeansFitter(
            model_path=str(model_path),
            device=args.device,
            precision=args.precision,
            deterministic=args.deterministic,
            overwrite=True,
            **params,
        )
        fit_out = fitter.run(documents)
        stats = dict(fit_out["stats"])
        stats.pop("train_seconds", None)
        emeans_source = str(stats["emeans_source"])

        with np.load(model_path, allow_pickle=False) as model:
            centroids = np.asarray(model["centroids"], dtype=np.float32)
            metadata = json.loads(str(model["metadata"]))
        metadata.pop("created_at", None)
        metadata.pop("emeans_haystack_version", None)

        clusterer = EmeansDocumentClusterer(model_path=str(model_path), device=args.device, return_distance=True)
        clustered = clusterer.run(documents)["documents"]
        score_key = "cluster_similarity" if cfg["spherical"] else "cluster_distance"
        cluster_ids = np.array([doc.meta["cluster_id"] for doc in clustered], dtype=np.int64)
        scores = np.array([doc.meta[score_key] for doc in clustered], dtype=np.float64)

        ranker = EmeansClusterRanker(model_path=str(model_path), top_k=None)
        ranked = ranker.run(clustered)["documents"]

        arrays[f"{name}__embeddings"] = embeddings
        arrays[f"{name}__scores_input"] = doc_scores
        arrays[f"{name}__centroids"] = centroids
        arrays[f"{name}__cluster_ids"] = cluster_ids
        arrays[f"{name}__scores"] = scores
        configs_meta[name] = {
            "params": params,
            "stats": stats,
            "metadata": metadata,
            "ranker_ids": [doc.id for doc in ranked],
        }

    meta = {
        "faiss_version": faiss.__version__,
        "numpy_version": np.__version__,
        "emeans_source": emeans_source,
        "device": args.device,
        "precision": args.precision,
        "deterministic": args.deterministic,
        "configs": configs_meta,
    }
    out = args.out_dir / f"golden_0_1_3{args.suffix}.npz"
    np.savez(out, meta_json=np.array(json.dumps(meta)), **arrays)
    print(f"wrote {out}")  # noqa: T201


if __name__ == "__main__":
    main()
