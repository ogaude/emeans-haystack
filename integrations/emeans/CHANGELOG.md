# Changelog

## 0.2.1

- Fixed: with `device="auto"` and random starting rows (the default `init="sample"`, or `"auto"` with `n * k` above 1e7), `stats["memory_estimate_bytes"]` was `None` after a GPU fit failed during training and ran again on the CPU. It now keeps the estimate of the GPU fit, when emeans-rocm gave one, as it already did with k-means++.
- The warning for a GPU fit that moves to the CPU now comes before the CPU fit for every `init`, and only once per fit. In 0.2.0, fits seeded with k-means++ logged one after the CPU fit. The text of the warning and of `stats["fallback_reason"]` changed; `stats["fallback_code"]` did not.
- Warnings that emeans-core logs during a fit now go through this package's logger, so they appear in Haystack's structured logs. If your logging setup turns the `emeans_core` logger off (`logging.config.dictConfig` does so by default when it runs after the import), the fallback warning still appears, but only after the CPU fit. Set `disable_existing_loggers` to `False` to get it before.
- The minimum is now `emeans-core>=0.2.7`, the first version that warns before every such CPU fit. The package's own code for this fallback is gone.
- After any such fallback, not only with k-means++, the log can contain one extra line per process saying that bf16 is not available on the CPU, even if you did not ask for bf16. It is harmless.

## 0.2.0

New fit defaults. They change what a fit without explicit values does; figures are from the defaults section of [benchmarks/RESULTS.md](https://github.com/ogaude/emeans-haystack/blob/main/benchmarks/RESULTS.md) (CPU and an RX 9060 XT, Cohere 768-d embeddings).

- `EmeansFitter` `nepochs`: default `5.0` -> `None`, which runs 20 passes when `n * k` is at most 1e7 and 5 above. At four sizes up to 1e7, 20 passes gave a median objective 0.09 to 1.15 % lower on CPU; the warm CPU fit took 2.2 to 4.3 times as long, at most 2.97 s. `nepochs=None` is accepted, and the stats and model metadata hold the passes run. A refit at these sizes gives other `cluster_id`s. To keep the old behaviour: `nepochs=5.0`.
- `EmeansFitter` and `EmeansDocumentClusterer` `gpu_threshold`: default `1e10` -> `1e7`. With `device="auto"`, more fits and assignments run on an available GPU; nothing changes without one. From `n * k = 1e8` every GPU engine was faster than the CPU, first fit included (100k x 65536: 230 s on CPU, 2.69 s with Triton BF16, whose objective there is 1.14 % higher). At exactly 1e7, with 20 passes, the first fit in a process was faster with emeans-rocm (0.98 vs 1.57 s at 10,000 x 1,000) but slower without it (2.05 s); these times do not include loading PyTorch, which comes on top once per process. A GPU fit gives other `cluster_id`s than a CPU fit of the same seed. To keep the old behaviour: `gpu_threshold=1e10` on both components.
- New `EmeansFitter` parameter `init`: `"sample"` (default, the only behaviour before), `"k-means++"` or `"auto"`. The README says when k-means++ helps. The method that ran is in `stats["init"]` and, as an optional key, in the model metadata.
- With `device="auto"`, a GPU fit that fails during training now starts again on the CPU instead of raising. (A fit whose memory estimate exceeds the free GPU memory already ran on the CPU in 0.1.x.) A warning is logged for each such CPU fit: before it starts when the fit begins from random rows (`init="sample"`, or `"auto"` with `n * k` above 1e7), after it when k-means++ chose the starting centroids (there emeans-core also warns before the fit; up to 0.2.6 only the first time in a process for each cause), and `stats["fallback_code"]` says why. `EmeansDocumentClusterer` now also uses the CPU, with a warning, when a GPU fails while assigning. Use `device="gpu"` to get the error.
- When bf16 or fp16 is listed for a GPU but does not pass its probe, for example because the GPU is out of memory, the fit runs in FP32 and a warning says so, also with `precision="auto"`.
- Pipelines saved by 0.1.x hold the old values explicitly, so they keep them when loaded, and they get `init="sample"`. Models saved by 0.1.x load and assign unchanged; the `.npz` format version is still 1.

Installation, devices and errors:

- AMD: the new `[rocm]` extra installs emeans-rocm (`emeans-core[rocm]`), which 0.1.x asked you to install by hand. Install ROCm PyTorch first, then `pip install "emeans-haystack[rocm]"`. Never use `[gpu]` on AMD: it would replace ROCm PyTorch. `[gpu]` is unchanged (PyTorch from PyPI, for NVIDIA).
- `device` accepts two new names on the fitter and the clusterer: `"gpu"` (any GPU) and `"rocm"` (AMD only; `RuntimeError` on another GPU). `"cuda"` still works and means `"gpu"`, but is deprecated and gives a `DeprecationWarning` once per process: use `"gpu"`.
- An empty embedding (`[]`) now raises `ValueError` naming the document, in the fitter, the clusterer, and the ranker when it has to assign that document.
- The text of `stats["fallback_reason"]` changed. Code that reacts to a fallback should test the new `stats["fallback_code"]`: `None`, `"no_gpu"`, `"no_gpu_backend"`, `"gpu_memory"` or `"gpu_error"`.

Engine and reports:

- e-means now runs through [emeans-core](https://github.com/ogaude/emeans-core), a package by the same author that calls the e-means of faiss-cpu or emeans-rocm. The package's own backend module is gone. With the same data, seed and the old option values, CPU fits are bit-identical to 0.1.3; this was checked on small test data with faiss-cpu 1.16.1 on one thread and numpy 2.5.5.
- A source checkout of emeans-rocm on the path is now used as is only when no emeans-rocm distribution is installed; otherwise the installed version decides. The "(source checkout)" labels of `stats["emeans_source"]` changed with it.
- Dependencies: `emeans-core>=0.2.2,<0.3` is new; 0.2.2 is the minimum because the fitter uses its option to skip the assignment pass after training, whose result it does not need. `faiss-cpu` and `packaging` are no longer direct dependencies; faiss-cpu still comes with emeans-core.
- New keys in `stats` and in the saved model's metadata: `rung` (the GPU backend option that ran, `None` on the CPU), `engine` (the e-means engine and its version) and `fallback_code`.
- After a GPU fit with `init="k-means++"` or `"auto"` fell back to the CPU, the log can contain one extra line per process saying that bf16 is not available on the CPU, even if you did not ask for bf16. It is harmless.
- Fixed: threads that share a component can no longer get the model of another path.

## 0.1.3

- emeans-rocm 0.2.9 is tested: `hatch run gpu-fork:gpu-tests` on an RX 9060 XT gives 19 passed, 6 skipped, as on 0.2.6. The supported range stays `>=0.2.5,<0.3`. The local `gpu-fork` env now pins `emeans-rocm==0.2.9`.
- The benchmark env `bench-gpu-fork` stays on `emeans-rocm==0.2.6`, so the published benchmark and determinism figures, measured on 0.2.6, remain reproducible.
- The GitHub README's reproducible-fits paragraph now says which GPU paths sum batch statistics without atomic additions: with cluster revival on (every fit at d > 2), emeans-rocm 0.2.6 and later do so on the Triton backend up to d = 4,096.
- No code or API change: the public API and the `.npz` model format are unchanged.

## 0.1.2

- The README now states the supported emeans-rocm range (`>=0.2.5,<0.3`) and what happens outside it: a release outside the range is not used, GPU fits run on the stock faiss-cpu e-means engine (on AMD in native FP32), a warning (once per process) names the installed version and the range, and `stats["emeans_source"]` is `"faiss-cpu <version>"`.
- Benchmark records now carry `unused_threshold` (benchmarks only, not the package).
- The README benchmark links are now absolute GitHub URLs, so they work on the PyPI page.
- First release on PyPI: `pip install emeans-haystack`. The README no longer asks to install from a clone.
- No code or API change: the public API and the `.npz` model format are unchanged.

## 0.1.1

- The package now passes an explicit `unused_threshold` (0.1, or 0.0 when d <= 2) to every e-means engine: stock faiss-cpu, emeans-rocm, the GPU probe and the assigners. emeans-rocm 0.2.6 changed its default to a cost-based threshold; the explicit value keeps the mass-based revival of 0.2.5 and stock faiss.
- `stats["unused_threshold"]` reports the value used.
- emeans-rocm 0.2.6 is tested; the supported range stays `>=0.2.5,<0.3`. The local GPU envs pin `emeans-rocm==0.2.6`.
- Benchmarks were rerun on emeans-rocm 0.2.6 (see `benchmarks/RESULTS.md`). Models saved with an earlier version load and assign unchanged, because assignment from saved centroids does not depend on the engine version. A refit on emeans-rocm 0.2.6 gives assignments (`cluster_id`s) that differ from a 0.2.5 fit about as much as a different seed does (on Cohere 100k, same-seed ARI between versions 0.27-0.40, between 0.2.5 seeds 0.25-0.39), because 0.2.6 places revived centroids differently at d > 2. Objectives stay close: within 1.342 %, lower on 0.2.6 in 71 of 96 main-cell records, largest at Cohere 100k x 65536 (1.5 rows per centroid).
- The public API and the `.npz` model format are unchanged.

## 0.1.0

First release.
