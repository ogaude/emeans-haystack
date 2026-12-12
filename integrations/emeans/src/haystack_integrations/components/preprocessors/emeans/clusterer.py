# SPDX-FileCopyrightText: 2026-present ogaude <ogaude.code@proton.me>
#
# SPDX-License-Identifier: Apache-2.0

import os
from dataclasses import replace
from typing import Any, Literal

import numpy as np
from emeans_core import Backend, l2_normalize, make_assigner
from haystack import Document, component, default_from_dict, default_to_dict, logging

from haystack_integrations.components.preprocessors.emeans._engine import DEVICES, map_device, select_backend
from haystack_integrations.components.preprocessors.emeans._model import EmeansModel, ModelCache, load_model
from haystack_integrations.components.preprocessors.emeans._utils import (
    check_bool,
    check_positive_int,
    check_threshold,
    extract_embeddings,
)
from haystack_integrations.components.preprocessors.emeans.fitter import EmeansFitter

logger = logging.getLogger(__name__)


@component
class EmeansDocumentClusterer:
    """
    Assigns each document to the nearest centroid of a saved e-means model.

    Every output document with an embedding gets `meta["cluster_id"]`, an `int` in `[0, k)`.

    ### Usage example

    ```python
    from haystack_integrations.components.preprocessors.emeans import EmeansDocumentClusterer

    clusterer = EmeansDocumentClusterer(model_path="clusters.npz")
    clustered = clusterer.run(documents=documents_with_embeddings)["documents"]
    print(clustered[0].meta["cluster_id"])
    ```
    """

    def __init__(
        self,
        model_path: str | None = None,
        return_distance: bool = False,
        batch_size: int = 65536,
        device: Literal["auto", "cpu", "gpu", "rocm", "cuda"] = "auto",
        gpu_threshold: float = 1e7,
        fit_if_missing: bool = False,
        fit_params: dict[str, Any] | None = None,
    ) -> None:
        """
        Create an EmeansDocumentClusterer.

        :param model_path: Model to load. May instead (or also) come from the `model_path` run input, which wins.
        :param return_distance: Also write the distance (Euclidean model) or cosine similarity (spherical model)
            to the assigned centroid.
        :param batch_size: Documents assigned per chunk. Affects memory only, not results.
        :param device: `"auto"`, `"cpu"`, `"gpu"` (any GPU), `"rocm"` (AMD GPU only) or `"cuda"`, a deprecated alias
            of `"gpu"`. With `"auto"`, a GPU error while assigning is logged as a warning and the assignment runs on the
            CPU; the GPU values raise.
        :param gpu_threshold: With `device="auto"`, a GPU is used only when `n * k` is at least this value. Also applies
            to the fit made by `fit_if_missing`, unless `fit_params` sets its own.
        :param fit_if_missing: Fit a model on this run's documents when no file exists at the model path.
        :param fit_params: Fitter parameters used when `fit_if_missing` is set, except `model_path`.
        """
        check_positive_int("batch_size", batch_size)
        check_bool("return_distance", return_distance)
        check_bool("fit_if_missing", fit_if_missing)
        check_threshold("gpu_threshold", gpu_threshold)
        if device not in DEVICES:
            msg = f"device must be one of {DEVICES}, got {device!r}"
            raise ValueError(msg)
        if fit_if_missing:
            self._validate_fit_params(fit_params)
        self.model_path = model_path
        self.return_distance = return_distance
        self.batch_size = int(batch_size)
        self.device = device
        self.gpu_threshold = gpu_threshold
        self.fit_if_missing = fit_if_missing
        self.fit_params = fit_params
        self._models = ModelCache()
        self._assigner_cache: tuple[EmeansModel, str, Any] | None = None

    @staticmethod
    def _validate_fit_params(fit_params: dict[str, Any] | None) -> None:
        if not isinstance(fit_params, dict) or not fit_params:
            msg = f"fit_params must be a non-empty dict when fit_if_missing=True, got {fit_params!r}"
            raise ValueError(msg)
        params = fit_params
        forbidden = sorted({"model_path", "overwrite"} & params.keys())
        if forbidden:
            msg = f"fit_params must not contain {forbidden}: the model path is the clusterer's and it never overwrites"
            raise ValueError(msg)
        try:
            # The fitter constructor only validates; it does no file access.
            EmeansFitter(model_path="<fit_if_missing>", **params)
        except TypeError as e:
            msg = f"fit_params is not a valid fitter configuration: {e}"
            raise ValueError(msg) from e

    def to_dict(self) -> dict[str, Any]:
        """
        Serialize the component to a dictionary.

        :returns: Dictionary with all init parameters.
        """
        return default_to_dict(
            self,
            model_path=self.model_path,
            return_distance=self.return_distance,
            batch_size=self.batch_size,
            device=self.device,
            gpu_threshold=self.gpu_threshold,
            fit_if_missing=self.fit_if_missing,
            fit_params=self.fit_params,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EmeansDocumentClusterer":
        """
        Deserialize the component from a dictionary.

        :param data: Dictionary produced by `to_dict`.
        :returns: The deserialized component.
        """
        return default_from_dict(cls, data)

    def warm_up(self) -> None:
        """Load the model for the init `model_path`, if one is set and available."""
        if self.model_path is None:
            return
        if os.path.exists(self.model_path) or not self.fit_if_missing:
            self._ensure_model(self.model_path)

    def _ensure_model(self, path: str, documents: list[Document] | None = None) -> tuple[EmeansModel, bool]:
        """Load the model, auto-fitting it first when allowed; also return whether the fit chose the backend."""
        warned = False
        if documents is not None and self.fit_if_missing and not os.path.exists(path):
            warned = self._auto_fit(path, documents)
        return self._models.get(path, load_model), warned

    def _assigner(self, model: EmeansModel, backend: Any) -> Any:
        """Return the assigner for `model` and `backend`, building it once and reusing it across runs."""
        cached = self._assigner_cache
        if cached is not None and cached[0] is model and cached[1] == backend.name:
            return cached[2]
        assigner = make_assigner(model.centroids, spherical=model.spherical, backend=backend)
        self._assigner_cache = (model, backend.name, assigner)
        return assigner

    def _assign(
        self, model: EmeansModel, backend: Backend, x: np.ndarray, *, cpu_allowed: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        """Assign all rows of `x`; when a GPU fails and `cpu_allowed`, log a warning and assign them on the CPU."""
        try:
            return self._assign_batches(model, backend, x)
        except Exception as error:
            if not cpu_allowed or backend.kind != "gpu":
                raise
            self._assigner_cache = None  # it holds the centroids on the GPU
            reason = f"{type(error).__name__}: {error}"
        # Outside the except block: the exception, which can hold GPU tensors, is gone before the CPU run.
        logger.warning(
            "GPU assignment failed on rung '{rung}' ({reason}); using the CPU", rung=backend.name, reason=reason
        )
        return self._assign_batches(model, Backend("cpu", "cpu"), x)

    def _assign_batches(self, model: EmeansModel, backend: Backend, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Assign `x` in chunks of `batch_size` rows and return all scores and labels."""
        assigner = self._assigner(model, backend)
        parts = [assigner.assign(x[lo : lo + self.batch_size]) for lo in range(0, len(x), self.batch_size)]
        return np.concatenate([scores for scores, _ in parts]), np.concatenate([labels for _, labels in parts])

    def _auto_fit(self, path: str, documents: list[Document]) -> bool:
        """
        Fit and save a model on `documents`.

        :returns: True when the fit ran with this component's device settings, so any backend fallback warning
            for this run has already been logged.
        """
        logger.info(
            "No model at {path}: fitting one on this run's documents; the clusters depend on the first batch seen",
            path=path,
        )
        params = {"device": self.device, "gpu_threshold": self.gpu_threshold, **(self.fit_params or {})}
        fitter = EmeansFitter(model_path=path, overwrite=False, **params)
        try:
            fitter.run(documents=documents)
            return params["device"] == self.device and params["gpu_threshold"] == self.gpu_threshold
        except FileExistsError:
            # Another writer created the file first; use theirs.
            logger.info("Model {path} was created concurrently; using it", path=path)
            return False

    @component.output_types(documents=list[Document])
    def run(self, documents: list[Document], model_path: str | None = None) -> dict[str, Any]:
        """
        Write `meta["cluster_id"]` on every document that has an embedding.

        :param documents: Documents to cluster. They are not modified; copies are returned in the same order.
            Documents without embedding are returned unchanged.
        :param model_path: Model to load; replaces the init value.
        :returns: A dictionary with the `documents`, in input order.
        :raises ValueError: If no model path is available, or on invalid embeddings.
        :raises FileNotFoundError: If the model file does not exist and `fit_if_missing` is not set.
        :raises RuntimeError: If a GPU device (`"gpu"`, `"rocm"` or the deprecated `"cuda"`) is requested and no GPU
            is usable.
        """
        path = model_path if model_path is not None else self.model_path
        if path is None:
            msg = "No model path: set model_path at init or pass it to run()"
            raise ValueError(msg)
        if not documents:
            return {"documents": []}

        positions, x = extract_embeddings(documents)
        n_skipped = len(documents) - len(positions)
        if n_skipped:
            logger.warning("{n} documents without embedding were returned unchanged", n=n_skipped)
        if not positions:
            return {"documents": list(documents)}

        core_device = map_device(self.device)
        if core_device in ("gpu", "rocm"):
            # Fail before _ensure_model, which may auto-fit and write a model file; k does not matter here.
            # The auto-fit or the selection below logs any warning.
            select_backend(device=core_device, n=len(positions), k=1, gpu_threshold=self.gpu_threshold, warn=False)
        model, fit_warned = self._ensure_model(path, documents)
        if x.shape[1] != model.d:
            msg = f"Embedding dimension mismatch: documents have dimension {x.shape[1]}, but the model has {model.d}"
            raise ValueError(msg)
        # An auto-fit in this run already logged any fallback warning; log it once per run (D-03).
        backend = select_backend(
            device=core_device,
            n=len(positions),
            k=model.k,
            gpu_threshold=self.gpu_threshold,
            warn=not fit_warned,
        )
        if model.spherical:
            x = l2_normalize(x, dtype=np.float64, ids=[documents[p].id for p in positions])

        scores, labels = self._assign(model, backend, x, cpu_allowed=core_device == "auto")
        metas: dict[int, dict[str, Any]] = {}
        for position, score, label in zip(positions, scores, labels, strict=True):
            meta = {**documents[position].meta, "cluster_id": int(label)}
            if self.return_distance:
                if model.spherical:
                    meta["cluster_similarity"] = float(np.clip(score, -1.0, 1.0))
                else:
                    meta["cluster_distance"] = float(max(score, 0.0))
            metas[position] = meta

        out = [replace(doc, meta=metas[i]) if i in metas else doc for i, doc in enumerate(documents)]
        return {"documents": out}
