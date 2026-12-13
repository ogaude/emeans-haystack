# SPDX-FileCopyrightText: 2026-present ogaude <ogaude.code@proton.me>
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable, Iterator

import emeans_core
import numpy as np
import pytest
from emeans_core import _select
from haystack import Document

NO_GPU = emeans_core.EnvInfo(torch_importable=False, gpu_available=False, is_rocm=False, emeans_rocm=False)


@pytest.fixture(autouse=True)
def _isolate_backend(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """
    Start every test with empty emeans-core caches and, unless it is a gpu test, an environment without a GPU.

    `emeans_core._select.detect_environment` is private, but selection and every GPU check reach it through that module,
    so patching it makes the unit suite behave the same in the local `gpu` env. `test_fitter.py` also uses private names
    of `emeans_core._backend` (`_fit_gpu`, `_fit_cpu`, `kmeans_plusplus`, `_GpuMemoryRefused`, `_SeedingFailed`), to
    make a GPU fit fail.
    """
    emeans_core.reset_backend_cache()
    emeans_core.clear_probe_cache()
    if request.node.get_closest_marker("gpu") is None:
        monkeypatch.setattr(_select, "detect_environment", lambda: NO_GPU)
    yield
    emeans_core.reset_backend_cache()
    emeans_core.clear_probe_cache()


@pytest.fixture
def make_docs() -> Callable[..., list[Document]]:
    """Return a factory for documents whose embeddings form well separated clusters."""

    def _make(n: int, d: int = 16, n_clusters: int = 4, seed: int = 0, unit: bool = True) -> list[Document]:
        rng = np.random.default_rng(seed)
        centres = rng.normal(size=(n_clusters, d))
        rows = centres[np.arange(n) % n_clusters] + 0.05 * rng.normal(size=(n, d))
        if unit:
            rows = rows / np.linalg.norm(rows, axis=1, keepdims=True)
        return [Document(content=f"doc {i}", embedding=row.tolist()) for i, row in enumerate(rows)]

    return _make
