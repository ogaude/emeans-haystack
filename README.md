# emeans-haystack

A [Haystack](https://haystack.deepset.ai) 3.x integration that exposes e-means as three components: a fitter that
trains it on document embeddings and saves a model, a clusterer that assigns a `cluster_id` to documents, and a
query-time ranker that keeps the best document of each cluster. e-means is Meta FAIR's mini-batch k-means
([paper](https://arxiv.org/abs/2611.09501)), shipped in faiss as `contrib/e_means`. Lloyd's k-means, the classic
algorithm, appears in this repository only as the baseline in the benchmarks. Fits and assignments run through
[emeans-core](https://github.com/ogaude/emeans-core), which picks the CPU or GPU engine.

Status: beta (0.2.0). See also my other [e-means repositories](https://github.com/ogaude?tab=repositories&q=e-means).

The package lives in [`integrations/emeans/`](integrations/emeans/README.md), and its README is the per-package
reference. It is kept identical to what would be contributed to haystack-core-integrations (see
[`UPSTREAM.md`](UPSTREAM.md)).

## Components

| Component | Haystack type | Import | Role |
|---|---|---|---|
| `EmeansFitter` | preprocessors | `haystack_integrations.components.preprocessors.emeans` | Fits e-means on document embeddings, saves a `.npz` model, returns `model_path` and `stats` |
| `EmeansDocumentClusterer` | preprocessors | `haystack_integrations.components.preprocessors.emeans` | Assigns `meta["cluster_id"]` to each document from a saved model |
| `EmeansClusterRanker` | rankers | `haystack_integrations.components.rankers.emeans` | Keeps the best-scored document of each cluster among retrieved documents (`top_k`) |

The ranker never clusters: it reads the `cluster_id` written at indexing time by the clusterer.

## Installation

```bash
pip install emeans-haystack                  # CPU: brings haystack-ai, emeans-core, faiss-cpu and numpy
```

For development, install from a clone instead: `pip install ./integrations/emeans`.

Requirements: Python 3.11 or newer, `haystack-ai>=3.5`, `emeans-core>=0.2.2,<0.3`, `numpy>=2.0`. emeans-core brings
`faiss-cpu>=1.16.0`, the first release that contains `faiss.contrib.e_means`.

**GPU, NVIDIA:**

```bash
pip install "emeans-haystack[gpu]"           # adds PyTorch from PyPI (CUDA build)
```

**GPU, AMD (ROCm):** install the ROCm build of PyTorch first, from AMD's or PyTorch's ROCm index, then:

```bash
pip install "emeans-haystack[rocm]"          # after ROCm PyTorch; adds emeans-rocm through emeans-core
```

Do **not** use `[gpu]` on AMD: it pulls the PyPI build of PyTorch, which would replace your ROCm build and leave you
on CPU.

On AMD, upstream e-means runs only in native FP32 through plain PyTorch. For the fast Triton kernels and BF16/FP16 on
RX 9000 (gfx120x) GPUs, use the `[rocm]` extra (new in 0.2.0). It is `emeans-core[rocm]`, which installs emeans-rocm
but not PyTorch; with emeans-core 0.2.6 that is emeans-rocm 0.2.12 or newer. `emeans-rocm` is optional: without it, AMD
fits run in native FP32. emeans-core sets the range of emeans-rocm releases it accepts when it runs, `>=0.2.5,<0.3`. A
release outside that range is not used: GPU fits run on the stock faiss-cpu e-means engine, a warning (once per process)
names the installed version and the range, and `stats["emeans_source"]` is `"faiss-cpu <version>"`.

Importing the package never imports PyTorch. PyTorch is loaded only when a GPU backend is considered.

## Quick Start

A CPU run of fit, cluster and rank on random embeddings; it downloads no model.

```python
import numpy as np
from haystack import Document
from haystack.components.retrievers.in_memory import InMemoryEmbeddingRetriever
from haystack.document_stores.in_memory import InMemoryDocumentStore

from haystack_integrations.components.preprocessors.emeans import EmeansDocumentClusterer, EmeansFitter
from haystack_integrations.components.rankers.emeans import EmeansClusterRanker

rng = np.random.default_rng(0)
docs = [Document(content=f"document {i}", embedding=rng.normal(size=64).tolist()) for i in range(500)]

# Fit once and save the model.
fitted = EmeansFitter(target_cluster_size=50, model_path="clusters.npz", overwrite=True).run(documents=docs)
stats = fitted["stats"]

# Assign a stable cluster_id to every document.
clustered = EmeansDocumentClusterer().run(documents=docs, model_path=fitted["model_path"])["documents"]

# Retrieve, then keep the best document of each cluster.
store = InMemoryDocumentStore()
store.write_documents(clustered)
query_embedding = rng.normal(size=64).tolist()
retriever = InMemoryEmbeddingRetriever(document_store=store, top_k=50)
retrieved = retriever.run(query_embedding=query_embedding)["documents"]
diverse = EmeansClusterRanker(top_k=5).run(documents=retrieved)["documents"]

print(stats["k"], stats["backend"])
for doc in diverse:
    print(doc.score, doc.meta["cluster_id"])
```

In real use a Haystack document embedder, for example `SentenceTransformersDocumentEmbedder` from
`sentence-transformers-haystack`, sits in front. The full pipelines are in [`examples/`](examples/): 01 indexing,
02 diverse retrieval, 03 new documents, 04 GPU.

## Fit settings

| Parameter | Default | Meaning |
|---|---|---|
| `nepochs` | `None` | 20 passes when `n * k` is at most 1e7, otherwise 5. Set a number to fix the passes |
| `init` | `"sample"` | How the starting centroids are chosen: `"sample"`, `"k-means++"` or `"auto"` |
| `gpu_threshold` | `1e7` | With `device="auto"`, a GPU is used only when `n * k` is at least this value. The clusterer has the same parameter and default |

`n` is the number of documents with an embedding and `k` the number of clusters. `stats["nepochs"]` and `stats["init"]`
report what ran. Before 0.2.0, fits ran 5 passes, always started from random rows and used a GPU from `n * k = 1e10`.

**When to choose `init="k-means++"`.** It spreads the starting centroids out instead of taking random rows. Try it on
small inputs, up to about 1,000 documents, whose clusters are well separated:

- On such synthetic data (20 to 1,024 rows, 20 passes), random rows gave an objective up to 24.9 % worse (20 rows,
  4 clusters), and 2.1 to 9.6 % worse at 1,024 rows and 32 clusters; at 100 rows and 4 clusters there was no difference
  ([emeans-core benchmarks](https://github.com/ogaude/emeans-core/blob/main/BENCHMARKS.md)).
- On real embeddings (Cohere, 1,000 to 100,000 rows) it made no consistent difference at any measured size
  ([results](benchmarks/RESULTS.md#defaults-haystack-vs-emeans-core)).

It is not the default because of its cost: it runs on the CPU even when the fit runs on a GPU, and its time grows with
`n * k`. At `n * k = 1e7` with 20 passes it made warm CPU fits about 1.5 times slower and warm GPU fits (Triton BF16) 9
to 21 times slower. `init="auto"` uses it only when `n * k` is at most 1e7; `init="k-means++"` uses it at every size.

```python
EmeansFitter(model_path="clusters.npz", target_cluster_size=20, init="k-means++")
```

## Backend selection

`EmeansFitter` chooses where to run with two parameters:

- `device`: `"auto"` (default), `"cpu"`, `"gpu"` (any GPU) or `"rocm"` (AMD only). With `"auto"`, a GPU is used only
  when `n * k` is at least `gpu_threshold` (default `1e7`). With `"gpu"` or `"rocm"` the fitter raises `RuntimeError`
  when no such GPU is usable. The old name `"cuda"` still works as a deprecated alias of `"gpu"`. The clusterer takes
  the same values.
- `precision`: `"auto"` (default), `"fp32"`, `"bf16"` or `"fp16"`. It sets the number format of the nearest-centroid
  search on the GPU. On CPU everything is FP32.

CPU fits always use the faiss-cpu e-means. On a GPU, `emeans-rocm` is used when it is installed and in the supported
range (on any GPU, AMD or NVIDIA); otherwise the stock faiss e-means runs on PyTorch. On AMD with emeans-rocm, if the
Triton backend fails its start-up probe, fits run in native FP32 and a warning plus `stats["fallback_reason"]` give the
probe error. If every emeans-rocm backend fails the probe, the stock engine is tried on the GPU in native FP32 before
falling back to the CPU.

With `device="auto"`, a GPU fit that fails, or that needs more memory than is free, starts again on the CPU. A warning
comes first, because the CPU fit can take much longer, and `stats["fallback_code"]` is `"gpu_error"` or `"gpu_memory"`.
When the fit is seeded with k-means++ (`init="k-means++"`, or `"auto"` with `n * k` up to 1e7), this warning follows the
CPU fit; emeans-core also warns before it, but up to 0.2.6 only the first time in a process for each cause.
The clusterer does the same when a GPU fails while assigning. To get an error instead, set `device="gpu"`.

The fit statistics tell you what ran:

| Key | Content |
|---|---|
| `backend` | `"cpu"`, `"gpu-triton"`, `"gpu-cute"` or `"gpu-pytorch"` |
| `emeans_source` | Package and version, for example `"faiss-cpu 1.16.1"` or `"emeans-rocm 0.2.16"` |
| `engine` | The engine as emeans-core names it, for example `"faiss-cpu 1.16.1 NumpyEmeans"` |
| `rung` | The GPU option that ran: `"rocm-triton"`, `"nvidia-auto"`, `"nvidia-triton"`, `"native"` or `"native-stock"`; `None` on the CPU |
| `fallback_code` | Why a GPU was not used: `"no_gpu"`, `"no_gpu_backend"`, `"gpu_memory"` or `"gpu_error"`; `None` without a fallback |
| `fallback_reason` | The same as text; on a GPU run, why emeans-rocm or its Triton kernels failed the start-up probe |
| `unused_threshold` | The revival threshold passed to the engine |

Use FP32 when stable `cluster_id`s matter: FP16/BF16 objectives stay close to FP32, but at about 100k rows they change
document assignments almost as much as reseeding does.

**Reproducible GPU fits:** `deterministic=False` is the default. With it, two GPU fits with the same `seed` can end in
different clusterings wherever batch statistics are summed with atomic additions. This package fits with cluster revival
on (`unused_threshold=0.1`) at every d > 2. With revival on, emeans-rocm 0.2.6 and later sum floating-point batch
statistics on the Triton backend (`stats["backend"]` `"gpu-triton"`) from label-sorted rows, without atomic additions,
up to d = 4,096. Other GPU paths may use atomic additions: d > 4,096, d <= 2 (no revival), the PyTorch backend
(`"gpu-pytorch"`), including the stock faiss-cpu e-means engine without emeans-rocm. `deterministic=True` turns on
`torch.use_deterministic_algorithms(True)` for the duration of training and then restores the previous setting. The
setting is process-wide, so other GPU work in the process runs deterministically meanwhile. On NVIDIA, also export
`CUBLAS_WORKSPACE_CONFIG=:4096:8` before starting the process. On CPU the parameter has no effect: CPU training is
already deterministic. Measured on an RX 9060 XT with emeans-rocm 0.2.6 (Triton, FP32, d = 768): an FP32 rerun with
`deterministic=True` gave identical centroids, assignments and objective in all 48 cells of the precision study
([benchmarks/RESULTS.md](benchmarks/RESULTS.md)). Runs without `deterministic=True` were not measured by this package;
the [emeans-rocm README](https://github.com/ogaude/e-means-rocm) reports FP32, FP16, BF16 and FP8 runs at d = 768
(Triton, revival on) as bit-identical without deterministic mode on the same GPU.

## Benchmarks

**e-means needs fewer passes to reach the same objective. It is not faster per pass.**

- Fewer passes than Lloyd's k-means (`faiss.Kmeans`, scikit-learn `KMeans`) to reach the same objective in all 5 sweep
  comparisons (k = 4096 and 16384). On 1M Cohere embeddings (768-d) with k = 16384, CPU e-means after 5 passes
  (objective 0.18569) beats `faiss.Kmeans` after 25 passes (0.18746). A pass costs about the same (114 vs 111 s/pass),
  so the wall time is 575 s vs 2765 s.
- On an AMD RX 9060 XT, GPU e-means was faster than CPU e-means cold in all 16 settings (Triton with `emeans-rocm`
  0.2.6, native with stock faiss-cpu 1.16.0; GPU times do not include loading PyTorch). At
  1M x 65536 on Cohere, FP32 against FP32: native FP32 31.1x, Triton FP32 27.5x; Triton BF16 on the GPU against FP32 on
  the CPU: 187.0x. The smallest gain is 4.1x at random 100k x 1024.
- Lloyd's k-means wins some cells. With 5 passes, the default at these sizes, CPU e-means has the lower objective in 11 of 14 comparable
  main cells. Lloyd's k-means is better at Cohere 100k x 65536 (e-means +22.22 %), random 100k x 16384 (+7.90 %) and
  random 100k x 65536 (+36.81 %). The two 65536 cells are degenerate, with 1.5 rows per centroid.
- Per pass, CPU e-means is not faster: it takes between 4 % less and 56 % more time than `faiss.Kmeans` (less only at
  random 100k x 65536), and scikit-learn `KMeans` is cheaper per pass at 100k.
- Random data (Gaussian noise, no cluster structure) is there mainly for speed, but it also counts in two of the 5 sweep
  comparisons and 7 of the 14 comparable cells. On Cohere alone, e-means has the lower objective in 6 of 7.

Every cut made for time or memory and every setting not run is listed in
[`benchmarks/RESULTS.md`](benchmarks/RESULTS.md) (see [Cuts and choices](benchmarks/RESULTS.md#cuts-and-choices) and
[Not run](benchmarks/RESULTS.md#not-run)). To reproduce, see [`benchmarks/README.md`](benchmarks/README.md).

## Examples

| File | What it shows |
|---|---|
| [`examples/01_index_corpus.py`](examples/01_index_corpus.py) | Embed a corpus, fit e-means, assign cluster ids and write to an `InMemoryDocumentStore` |
| [`examples/02_diverse_retrieval.py`](examples/02_diverse_retrieval.py) | Retrieve a diverse top 5, the best document from each cluster, with `EmeansClusterRanker` |
| [`examples/03_cluster_new_documents.py`](examples/03_cluster_new_documents.py) | Assign new documents to the clusters of an existing model with `EmeansDocumentClusterer` |
| [`examples/04_large_corpus_gpu.py`](examples/04_large_corpus_gpu.py) | Fit e-means on a large corpus on a GPU (synthetic 768-d embeddings) |
| [`examples/_shared.py`](examples/_shared.py) | Shared helpers: a small multi-topic corpus and the Quick Start indexing pipeline |

Examples 01 to 03 use `SentenceTransformersDocumentEmbedder`, which downloads a model on first use. Run them from
`integrations/emeans`:

```bash
cd integrations/emeans
hatch run examples:run ../../examples/01_index_corpus.py
```

Example 04 needs an environment with a GPU build of PyTorch:

```bash
hatch run gpu:run ../../examples/04_large_corpus_gpu.py        # or gpu-fork:run with emeans-rocm installed
```

## Repository layout

| Path | Content |
|---|---|
| [`integrations/emeans/`](integrations/emeans/) | The package, laid out to move unchanged into deepset-ai/haystack-core-integrations: `src/`, `tests/`, `pydoc/`, `pyproject.toml`, `CHANGELOG.md` |
| [`benchmarks/`](benchmarks/) | Benchmark scripts with their own `pyproject.toml`, the grid runner, committed results and [`RESULTS.md`](benchmarks/RESULTS.md) |
| [`examples/`](examples/) | Runnable pipelines built on the components |
| [`hayhooks-smoke/`](hayhooks-smoke/) | Local smoke test that serves the clusterer and ranker with Hayhooks on CPU, with its own `pyproject.toml` |
| [`UPSTREAM.md`](UPSTREAM.md) | Hand-off checklist and draft proposal for the upstream move |
| [`.github/workflows/emeans.yml`](.github/workflows/emeans.yml) | The CI workflow |
| [`LICENSE`](LICENSE) | Apache-2.0 |

## Development

All tooling runs through hatch, never `python` or `pip` directly. Run from `integrations/emeans`:

```bash
cd integrations/emeans
hatch run fmt-check        # ruff lint and format check
hatch run fmt              # ruff fix and format
hatch run test:types       # mypy on both component namespaces
hatch run test:unit        # unit tests
hatch run docs             # build the API docs
```

GPU tests are marked `integration` and `gpu`, so `hatch run test:unit` and CI never run them. They are local only:
`hatch run gpu:gpu-tests` (upstream e-means) or `hatch run gpu-fork:gpu-tests` (installs `emeans-core[rocm]`
with `emeans-rocm` locked to 0.2.16). They skip when PyTorch sees no GPU. The `gpu` env installs an exact ROCm build of torch from AMD's index; the
comment above `[tool.hatch.envs.gpu]` in `integrations/emeans/pyproject.toml` records the accepted risk of that setup.

### Hayhooks smoke test

`hayhooks-smoke/` checks that `EmeansDocumentClusterer` and `EmeansClusterRanker` work when served by Hayhooks 2.5.0
on CPU. It fits a small model on synthetic embeddings, starts a local Hayhooks server on a free `127.0.0.1` port,
deploys both components as pipeline wrappers that rebuild the pipeline with `Pipeline.loads()` (so `to_dict` and
`from_dict` are exercised), calls the run endpoints over HTTP and asserts that `cluster_id` comes back as a JSON
integer and that the ranker returns one best document per cluster. The wrappers are used because the YAML endpoint of
Hayhooks 2.5.0 passes `list[Document]` inputs to components as plain dicts. It is local only, not part of CI, and
downloads no model. It lives outside `integrations/emeans/` so the integration stays a clean copy for the upstream move.

```bash
cd hayhooks-smoke
hatch run smoke
hatch run lint
```

## CI

The workflow [`.github/workflows/emeans.yml`](.github/workflows/emeans.yml) is named `Test / emeans`.

- Triggers: pull requests and pushes to `main` that change the package (not its top-level `*.md` files) or the workflow,
  a nightly schedule (`0 0 * * *`), and a manual start.
- Matrix: a push runs Python 3.11 only; pull requests and the schedule run `["3.11", "3.15"]`.
- Lint (`hatch run fmt-check && hatch run test:types`) runs on Python 3.11 only.
- Unit tests run with `hatch run test:unit-cov-retry`, plus a run against the lowest direct dependency versions.
- The nightly run also tests against Haystack `main`.
- A Build job runs `hatch build` and checks the distributions.

GPU tests cannot run on GitHub Actions. Actions are pinned to commit SHAs.

## License

`emeans-haystack` is distributed under the Apache-2.0 license (see [`LICENSE`](LICENSE)).

Third-party notices:

- e-means is developed by Meta FAIR and ships in faiss (`faiss.contrib.e_means`) under the MIT license
  (Copyright (c) Facebook, Inc. and its affiliates). This package does not include its code; faiss-cpu
  is installed through emeans-core.
- emeans-core, a required dependency by the same author, is distributed under the MIT license.
- emeans-rocm (optional, installed only by the `[rocm]` extra) packages Meta's e-means code and is distributed under the MIT license.

## Citation

If you use e-means, cite the paper:

```bibtex
@misc{bessa2026emeans,
  title  = {{e-means}: outperforming {k-means} (in one-tenth the epochs)},
  author = {Bessa, Swann and Mazar{\'e}, Pierre-Emmanuel and Szilvasy, Gergely and
            Touvron, Hugo and Picard, David and Douze, Matthijs and J{\'e}gou, Herv{\'e}},
  year   = {2026},
  note   = {Preprint},
  url    = {https://arxiv.org/abs/2611.09501}
}
```
