# emeans-haystack

[![PyPI - Version](https://img.shields.io/pypi/v/emeans-haystack.svg)](https://pypi.org/project/emeans-haystack)
[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/emeans-haystack.svg)](https://pypi.org/project/emeans-haystack)

- [Integration page](https://haystack.deepset.ai/integrations/emeans)
- [Changelog](https://github.com/deepset-ai/haystack-core-integrations/blob/main/integrations/emeans/CHANGELOG.md)

---

## Installation

```bash
pip install emeans-haystack            # CPU: brings haystack-ai, emeans-core, faiss-cpu and numpy
```

Requirements: Python 3.11 or newer, `haystack-ai>=3.5`, `emeans-core>=0.2.2,<0.3`, `numpy>=2.0`. emeans-core brings
`faiss-cpu>=1.16.0`, the first release that contains `faiss.contrib.e_means`.

Fits and assignments run through [emeans-core](https://github.com/ogaude/emeans-core), which picks the CPU or GPU
engine.

**GPU, NVIDIA:**

```bash
pip install "emeans-haystack[gpu]"     # adds PyTorch from PyPI (CUDA build)
```

**GPU, AMD (ROCm):** install the ROCm build of PyTorch first, from AMD's or PyTorch's ROCm index, then:

```bash
pip install "emeans-haystack[rocm]"    # after ROCm PyTorch; adds emeans-rocm through emeans-core
```

Do **not** use `[gpu]` on AMD: it pulls the PyPI build of PyTorch, which would replace your ROCm build and leave you
on CPU.

On AMD, upstream e-means runs only in native FP32 through plain PyTorch. For the fast Triton kernels and BF16/FP16 on
RX 9000 (gfx120x) GPUs, use the `[rocm]` extra (new in 0.2.0). It is `emeans-core[rocm]`, which installs emeans-rocm
but not PyTorch; with emeans-core 0.2.6 that is emeans-rocm 0.2.12 or newer.
[emeans-rocm](https://pypi.org/project/emeans-rocm/) (import name `emeans_rocm`, source at
https://github.com/ogaude/e-means-rocm) is the author's package of Meta's e-means code under its MIT license. emeans-core sets the supported range of emeans-rocm releases, `>=0.2.5,<0.3`. A release outside that range is not used: GPU fits run on the stock faiss-cpu e-means engine (on AMD in native FP32, `stats["backend"]` `"gpu-pytorch"`), a warning (once per process) names the installed version and the range, and `stats["emeans_source"]` is `"faiss-cpu <version>"`. A source checkout of emeans-rocm on the path is used as is only when no emeans-rocm distribution is installed; otherwise the version of the installed distribution decides. When emeans-rocm
is installed, the GPU backends use it on every GPU, AMD and NVIDIA. Its NVIDIA path has not been re-run on hardware,
so NVIDIA users who want the verified path leave it uninstalled. On AMD, if its Triton backend fails the start-up
probe (for example, no Triton in your ROCm PyTorch), fits run in native FP32, and a warning (once per process) and
`stats["fallback_reason"]` give the probe error. If every one of its GPU backends fails the probe on your GPU, the
stock faiss-cpu e-means engine is tried on the GPU in native FP32 before falling back to the CPU; a warning and
`stats["fallback_reason"]` name the backends that failed. CPU fits always use the faiss-cpu e-means. The fitter's
`stats["emeans_source"]` names the package and version that ran, for example `"emeans-rocm 0.2.16"` or
`"faiss-cpu 1.16.1"`, and `stats["backend"]` which backend ran.

`device` is `"auto"` (default), `"cpu"`, `"gpu"` (any GPU) or `"rocm"` (AMD only), on the fitter and the clusterer. With
`"gpu"` or `"rocm"`, a `RuntimeError` is raised when no such GPU is usable. The old name `"cuda"` still works as a
deprecated alias of `"gpu"`.

With `device="auto"`, a GPU fit that fails, or that needs more memory than is free, starts again on the CPU. A warning
comes first, because the CPU fit can take much longer, and `stats["fallback_code"]` is `"gpu_error"` or `"gpu_memory"`.
When the fit is seeded with k-means++ (`init="k-means++"`, or `"auto"` with `n * k` up to 1e7), this warning follows the
CPU fit; emeans-core also warns before it, but up to 0.2.6 only the first time in a process for each cause.
The clusterer does the same when a GPU fails while assigning. To get an error instead, set `device="gpu"`.

The package passes `unused_threshold=0.1` (`0.0` when d <= 2) to every e-means engine, so it always uses mass-based
revival of unused clusters, also on faiss-cpu 1.16.1 and on emeans-rocm 0.2.6, whose own default is cost-based;
`stats["unused_threshold"]` reports the value used. The engine version still matters for a new fit: faiss-cpu 1.16.1
and emeans-rocm 0.2.6 place revived centroids differently from the releases before them. CPU objectives on faiss-cpu
1.16.1 were up to 1.30 % lower than on 1.16.0 in a check of 8 sizes with one seed, most at 100k x 65536 (1.5 rows per
centroid). A refit on emeans-rocm 0.2.6 gives assignments (`cluster_id`s) that differ from those of a 0.2.5 fit about
as much as a different seed does, while the objectives stay close (figures under Benchmarks). Models saved with an
earlier version load and assign unchanged, because assignment from saved centroids does not depend on the engine
version. The benchmark figures below are for emeans-rocm 0.2.6.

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
`sentence-transformers-haystack`, sits in front. The full pipelines are in the repository's
[examples](https://github.com/ogaude/emeans-haystack/tree/main/examples): 01 indexing, 02 diverse retrieval, 03 new
documents, 04 GPU.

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
  ([results](https://github.com/ogaude/emeans-haystack/blob/main/benchmarks/RESULTS.md#defaults-haystack-vs-emeans-core)).

It is not the default because of its cost: it runs on the CPU even when the fit runs on a GPU, and its time grows with
`n * k`. At `n * k = 1e7` with 20 passes it made warm CPU fits about 1.5 times slower and warm GPU fits (Triton BF16) 9
to 21 times slower. `init="auto"` uses it only when `n * k` is at most 1e7; `init="k-means++"` uses it at every size.

```python
EmeansFitter(model_path="clusters.npz", target_cluster_size=20, init="k-means++")
```

## Benchmarks

- e-means needs fewer passes than Lloyd's k-means (`faiss.Kmeans`, scikit-learn `KMeans`) to reach the same objective in all 5 sweep comparisons (k = 4096 and 16384); its passes are not faster, and with 5 passes, the default at these sizes, Lloyd's k-means keeps the better objective in 3 settings (below). On 1M Cohere embeddings (768-d) with k = 16384 (pass-sweep medians), CPU e-means after 5 passes (objective 0.18569) beats `faiss.Kmeans` after 25 passes (0.18746); at the 25-pass points a pass costs about the same (114 vs 111 s/pass), so 575 s vs 2765 s.
- On an AMD RX 9060 XT, GPU e-means was faster than CPU e-means cold in all 16 settings and warm in all 12 that have a CPU warm time (Triton with `emeans-rocm` 0.2.6, native with stock faiss-cpu 1.16.0; GPU times do not include loading PyTorch). FP32 against FP32 at 1M x 65536 on Cohere (cold, end-to-end, CPU 2232 s): native FP32 31.1x, Triton FP32 27.5x; Triton BF16 on the GPU against FP32 on the CPU: 187.0x (11.9 s). The smallest gain is 4.1x at random 100k x 1024. Against emeans-rocm 0.2.5 on the same cells, the median cold fit time ratio is 0.99 (warm 0.85). A refit on 0.2.6 gives assignments that differ from a 0.2.5 fit about as much as a different seed does: on Cohere 100k the median same-seed ARI between versions is 0.27-0.40, against a median of 0.25-0.39 between 0.2.5 seeds and 1.0 for a BF16 0.2.5 rerun. The objectives stay close: within 1.342 % of 0.2.5 and lower on 0.2.6 in 71 of 96 main-cell records, the largest difference at Cohere 100k x 65536 (1.5 rows per centroid). Models saved before load and assign unchanged ([comparison](https://github.com/ogaude/emeans-haystack/blob/main/benchmarks/RESULTS.md)).
- Without a GPU, on real data (Cohere), CPU e-means finishes sooner than Lloyd's k-means with an objective within 0.5 % in 6 of 7 comparable settings (11 of 14 over both datasets). Lloyd's k-means has the better objective in 3 settings: 100k x 65536 on both datasets (degenerate: 1.5 rows per centroid; e-means +22.22 % on Cohere, +36.81 % on random) and random 100k x 16384 (e-means +7.90 %).
- On real data, FP16/BF16 objectives are between -0.070 % and +0.055 % of FP32, but at about 100k rows they change document assignments almost as much as reseeding does: use FP32 when stable `cluster_id`s matter.
- Full tables, protocol, every cut made for time or memory and the settings not run: [benchmarks/RESULTS.md](https://github.com/ogaude/emeans-haystack/blob/main/benchmarks/RESULTS.md). Random data (Gaussian noise, no cluster structure) is there mainly for speed, but it also counts in two of the 5 sweep comparisons and 7 of the 14 comparable settings.

## Contributing

Refer to the general [Contribution Guidelines](https://github.com/deepset-ai/haystack-core-integrations/blob/main/CONTRIBUTING.md).

GPU tests are marked `integration` and `gpu`, so `hatch run test:unit` and CI never run them. They are local
only: run them with `hatch run gpu:gpu-tests` (upstream e-means) or `hatch run gpu-fork:gpu-tests` (installs
`emeans-rocm` 0.2.16 from PyPI). They skip when PyTorch sees no GPU.

## License

`emeans-haystack` is distributed under the Apache-2.0 license (see `LICENSE.txt`).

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
