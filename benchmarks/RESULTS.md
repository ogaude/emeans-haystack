# Benchmark results

Generated 2026-12-12T21:35:34+00:00.
- host: rx9060xt
- CPU: Intel(R) Core(TM) Ultra 5 225
- cores: 10
- GPU: AMD Radeon RX 9060 XT
- torch: 2.14.0+rocm10.1.0
- HIP: 7.16.26385
- faiss: 1.16.0
- scikit-learn: 1.9.1
- e-means engine per method:
  - emeans-cpu: faiss-cpu
  - emeans-gpu-native-fp32: faiss-cpu
  - emeans-gpu-triton-bf16: emeans-rocm 0.2.6
  - emeans-gpu-triton-fp32: emeans-rocm 0.2.6
- versions of the spot check and of the defaults section:
  - torch: 2.14.0+rocm10.1.0
  - HIP: 7.16.26385
  - faiss: 1.16.1
  - emeans-core: 0.2.6
  - e-means engine per method:
    - emeans-cpu: faiss-cpu 1.16.1
    - emeans-gpu-native-fp32: faiss-cpu 1.16.1
    - emeans-gpu-triton-bf16: emeans-rocm 0.2.16
    - emeans-gpu-triton-fp32: emeans-rocm 0.2.16

## Headline

- e-means needs fewer passes (epochs) than Lloyd's k-means (`faiss.Kmeans`, scikit-learn `KMeans`) to reach the same objective in all 5 sweep comparisons (k = 4096 and 16384). It is not faster per pass on CPU; the wall-time gain comes from the fewer passes. Exceptions at 5 passes in the main cells: see the line below.
- cohere 100k x 4096: CPU e-means reaches the objective `faiss.Kmeans` has after 25 passes (0.21433) within 5 passes (0.20978), pass ratio 5.0-12.5x; at the 25-pass points an e-means pass costs +16 % (3.42 vs 2.95 s/pass), at the 5 passes quoted e-means takes 3.71 s/pass (+26 % vs `faiss.Kmeans`); 18.5 s vs 73.7 s on the same CPU (pass-sweep medians; the main-cell runs give 17.1 s vs 73.2 s).
- cohere 1M x 16384: CPU e-means reaches the objective `faiss.Kmeans` has after 25 passes (0.18746) within 5 passes (0.18569), pass ratio 5.0-12.5x; at the 25-pass points a pass costs about the same (114 vs 111 s/pass), at the 5 passes quoted e-means takes 115 s/pass (+4 % vs `faiss.Kmeans`); 575 s vs 2765 s on the same CPU (pass-sweep medians; the main-cell runs give 578 s vs 2797 s).
- random 100k x 4096: CPU e-means reaches the objective `faiss.Kmeans` has after 25 passes (719.94) within 2 passes (716.73), pass ratio 12.5-25.0x; at the 25-pass points an e-means pass costs +13 % (3.08 vs 2.73 s/pass), at the 2 passes quoted e-means takes 3.18 s/pass (+17 % vs `faiss.Kmeans`); 6.36 s vs 68.1 s on the same CPU (pass-sweep medians).
- Per pass, CPU e-means is not faster than Lloyd: scikit-learn `KMeans` is cheaper per pass at 100k (cohere 100k x 4096: 3.42 vs 1.07 s/pass; random 100k x 4096: 3.08 vs 1.03 s/pass, 25-pass points), so the wall-time gain there is smaller than the pass gain.
- At cohere 1M x 16384, `faiss.Kmeans` used all 25 passes and was still improving (10 -> 25 passes: 0.18856 -> 0.18746), so 1M comparisons are against Lloyd at 25 passes, not at convergence.
- random 100k x 4096: after 5 passes the CPU e-means objective is flat and not monotone (5/10/25 passes: 713.15 / 713.67 / 713.45); reported as found.
- At its default 5 passes CPU e-means has a lower objective than the best Lloyd's k-means run in 11 of 14 comparable main cells; Lloyd is better at cohere 100k x 65536 (+22.22 %, degenerate: 1.5 rows per centroid), random 100k x 16384 (+7.90 %, reported as found; cohere at the same size: -0.69 %), random 100k x 65536 (+36.81 %, degenerate: 1.5 rows per centroid).
- GPU (AMD Radeon RX 9060 XT): the best GPU e-means run is faster than CPU e-means (cold in all 16 cells, warm in all 12 cells that have a CPU warm time); at cohere 1M x 65536 (cold, end-to-end, CPU e-means 2232 s), FP32 against FP32: `emeans-gpu-native-fp32` 31.1x (71.9 s), `emeans-gpu-triton-fp32` 27.5x (81.1 s); `emeans-gpu-triton-bf16` 187.0x (11.9 s), BF16 on the GPU against FP32 on the CPU; smallest gain 4.1x at random 100k x 1024 (cold: `emeans-gpu-triton-bf16` 1.28 s end-to-end vs 5.21 s).
- Versions: the e-means figures of this headline, of the main tables and of the pass sweep were measured in November 2026, before the package moved to emeans-core. A spot check on the current versions (below) covers main cells only, not the pass sweep.

## Protocol

- Every method trains the same k from the same starting centroids: a seeded sample of k distinct data rows.
- Passes per method: e-means `nepochs` 5 (the `EmeansFitter` default above n x k = 1e7, so at every size of the main grid and the pass sweep), `faiss.Kmeans` `niter` 25, scikit-learn `KMeans` `max_iter` 300, `tol` 1e-4, `n_init` 1. One e-means pass costs about the same distance evaluations as one Lloyd iteration, so the pass sweep compares equal work.
- No subsampling: `faiss.Kmeans` `max_points_per_centroid` 2**30, e-means `None`.
- scikit-learn runs at 100k rows only, to save time: `faiss-lloyd` is the Lloyd baseline at every size, so the 1M rows have no scikit-learn entries.
- Final objective: mean squared distance to the nearest centroid, from one exact FP32 CPU scorer (`faiss.IndexFlatL2`), never a library's own objective. The `vs faiss` column is the relative difference to the Lloyd `faiss-lloyd` median objective in the same cell.
- Real data is spherical. `faiss-lloyd` (`faiss.Kmeans(spherical=True)`) normalises its centroids to unit length after every iteration: it is the true spherical Lloyd baseline, and spherical comparisons should be read against it. scikit-learn has no spherical mode: `sklearn-lloyd` runs Euclidean Lloyd on the unit-norm rows and projects its final centroids to unit length once, after training, so it is scored on the sphere but is not spherical Lloyd (no projection per iteration). The Cohere file's rows are not unit-norm (raw L2 norms about 12 to 17.5): the harness normalises every row to unit length when it loads them. Random data is Euclidean and is for speed only: Gaussian noise has no cluster structure.
- The real 100k set is a seeded, sorted random subset of the 1M Cohere rows: seed 20261105 (`COHERE_SUBSET_SEED` in `data.py`), row-index sha256 `19fd6db7de0e1f3c90a6bf0a4ad6e370a4a92fe07bbaa17b590018286ca6ac72`. Per record, 216 of the 594 real-data speed records carry the subset seed, row-index sha256 and raw norm range (`emeans-gpu-triton-bf16`, `emeans-gpu-triton-fp32`), and so do all 48 precision records. The `emeans-cpu`, `emeans-gpu-native-fp32`, `faiss-lloyd`, `sklearn-lloyd` records predate these fields.
- Cold: the first run in a fresh process, including the backend probe and Triton JIT with the persistent Triton cache (recorded per row). Warm: a repeat in the same process. Host-to-device transfer is timed separately and subtracted; GPU end-to-end below adds it back. At the existing sizes the CPU methods, Lloyd included, are timed with their imports. The GPU methods import PyTorch before the clock starts, at every size, so GPU cold times do not include it. At the small sizes of the defaults section no import is timed.
- The small sizes of the defaults section seed themselves (no shared start), run 10 seeds per cell and have no Lloyd baseline.
- Time cap: a cell whose probe estimate exceeds the cap is listed as `not run: est. X h`, never dropped; a worker past its hard timeout is listed as `timed out after X h`.
- 100k x 65536 is degenerate: about 1.5 points per centroid.
- Lloyd's k-means is the baseline here; e-means is a mini-batch k-means.
- Marks are computed from the data. `GPU does not help`: the best GPU e-means end-to-end median is not below the CPU e-means median. `CPU e-means wins`: CPU e-means is strictly faster than every other method (GPU end-to-end) and its objective is within OBJECTIVE_TOLERANCE = 0.005 (0.5 %) of the best Lloyd median. A `(cold)` suffix means the cold timings were compared.

## Passes to the same objective

The measured advantage of e-means is fewer passes (epochs) to reach the same objective, not faster passes (per-pass cost below). Target: the Lloyd's k-means median objective at its largest swept pass count (25 requested; passes actually used shown). `e-means passes`: the fewest swept CPU e-means passes whose median objective is at or below the target. Swept points are 1, 2, 5, 10, 25, nothing is interpolated, so the pass ratio is a range: e-means got there after the previous point and by this one. `one step earlier` is the previous point's distance to the target. `Lloyd to match e-means at 5`: the fewest swept Lloyd passes reaching CPU e-means' objective at its default 5 passes. Seconds are cold medians on the same CPU; s/pass is taken from each method's 25-pass point.

Per-pass cost of CPU e-means relative to Lloyd's k-means (same CPU, cold medians):

- sweep, 25-pass points, cohere 100k x 4096 vs `faiss-lloyd`: +15.9 % (3.42 vs 2.95 s/pass)
- sweep, 25-pass points, cohere 100k x 4096 vs `sklearn-lloyd`: 3.2x (3.42 vs 1.07 s/pass)
- sweep, 25-pass points, cohere 1M x 16384 vs `faiss-lloyd`: +3.5 % (114 vs 111 s/pass)
- sweep, 25-pass points, random 100k x 4096 vs `faiss-lloyd`: +12.9 % (3.08 vs 2.73 s/pass)
- sweep, 25-pass points, random 100k x 4096 vs `sklearn-lloyd`: 3.0x (3.08 vs 1.03 s/pass)
- main cells, k = 1024, vs `faiss-lloyd`: +47 % to +56 % (4 cells)
- main cells, k = 4096, vs `faiss-lloyd`: +13 % to +17 % (4 cells)
- main cells, k = 16384, vs `faiss-lloyd`: +3 % to +7 % (4 cells)
- main cells, k = 65536, vs `faiss-lloyd`: -4 % to +3 % (2 cells)
- main cells, k = 1024, vs `sklearn-lloyd`: 4.1x to 4.6x (2 cells)
- main cells, k = 4096, vs `sklearn-lloyd`: 3.3x (2 cells)
- main cells, k = 16384, vs `sklearn-lloyd`: 3.0x to 3.1x (2 cells)
- main cells, k = 65536, vs `sklearn-lloyd`: 2.6x to 3.0x (2 cells)

| data | n | k | Lloyd method | Lloyd passes used | Lloyd objective | Lloyd s/pass | Lloyd s | e-means passes | e-means objective | e-means s/pass | e-means s | pass ratio | time ratio | one step earlier | Lloyd to match e-means at 5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cohere | 100k | 4096 | faiss-lloyd | 25 | 0.21433 | 2.95 | 73.7 | 5 | 0.20978 | 3.42 | 18.5 | 5.0-12.5x | 4.0x | 2 passes: +0.07 % | not within 25 |
| cohere | 100k | 4096 | sklearn-lloyd | 25 | 0.21448 | 1.07 | 26.8 | 2 | 0.21447 | 3.42 | 7.07 | 12.5-25.0x | 3.8x | 1 pass: +5.28 % | not within 25 |
| cohere | 1M | 16384 | faiss-lloyd | 25 | 0.18746 | 111 | 2765 | 5 | 0.18569 | 114 | 575 | 5.0-12.5x | 4.8x | 2 passes: +0.79 % | not within 25 |
| random | 100k | 4096 | faiss-lloyd | 25 | 719.94 | 2.73 | 68.1 | 2 | 716.73 | 3.08 | 6.36 | 12.5-25.0x | 10.7x | 1 pass: +0.78 % | not within 25 |
| random | 100k | 4096 | sklearn-lloyd | 25 | 719.94 | 1.03 | 25.8 | 2 | 716.73 | 3.08 | 6.36 | 12.5-25.0x | 4.1x | 1 pass: +0.78 % | not within 25 |

## e-means at 5 passes vs Lloyd's k-means, per main cell

CPU e-means at its default 5 passes against the Lloyd's k-means run (`faiss.Kmeans`, scikit-learn `KMeans`) with the lowest median objective in the cell, at the passes it used (medians over seeds). scikit-learn stops on `tol` 1e-4 (converged); `faiss.Kmeans` runs at most 25 passes and may stop earlier. Cold medians on the same CPU. `CPU e-means wins (CPU only)`: without a GPU, CPU e-means is faster than every CPU Lloyd run and its objective is within 0.5 % of the best Lloyd median.

| data | mode | n | k | rows per centroid | e-means objective | e-means s | e-means s/pass | best Lloyd | Lloyd passes | Lloyd objective | Lloyd s | Lloyd s/pass | e-means vs Lloyd | mark |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cohere | spherical | 100k | 1024 | 97.7 | 0.23717 | 5.63 | 1.13 | sklearn-lloyd | converged (tol 1e-4) after 71 | 0.23913 | 17.4 | 0.245 | -0.82 % | CPU e-means wins (CPU only) |
| cohere | spherical | 100k | 4096 | 24.4 | 0.20978 | 17.1 | 3.42 | faiss-lloyd | ran all 25 | 0.21433 | 73.2 | 2.93 | -2.12 % | CPU e-means wins (CPU only) |
| cohere | spherical | 100k | 16384 | 6.1 | 0.16549 | 61.5 | 12.3 | faiss-lloyd | stopped after 20 of 25 | 0.16664 | 230 | 11.5 | -0.69 % | CPU e-means wins (CPU only) |
| cohere | spherical | 100k | 65536 | 1.5 | 0.066174 | 233 | 46.6 | faiss-lloyd | stopped after 6 of 25 | 0.054142 | 272 | 45.4 | +22.22 % |  |
| cohere | spherical | 1M | 1024 | 976.6 | 0.23943 | 51.6 | 10.3 | faiss-lloyd | ran all 25 | 0.23995 | 175 | 7 | -0.22 % | CPU e-means wins (CPU only) |
| cohere | spherical | 1M | 4096 | 244.1 | 0.21664 | 156 | 31.3 | faiss-lloyd | ran all 25 | 0.21764 | 691 | 27.6 | -0.46 % | CPU e-means wins (CPU only) |
| cohere | spherical | 1M | 16384 | 61.0 | 0.18569 | 578 | 116 | faiss-lloyd | ran all 25 | 0.18746 | 2797 | 112 | -0.94 % | CPU e-means wins (CPU only) |
| cohere | spherical | 1M | 65536 | 15.3 | 0.15387 | 2232 | 446 | not run | - | - | - | - | - |  |
| random | euclidean | 100k | 1024 | 97.7 | 744 | 5.21 | 1.04 | sklearn-lloyd | converged (tol 1e-4) after 38 | 747.36 | 9.55 | 0.251 | -0.45 % | CPU e-means wins (CPU only) |
| random | euclidean | 100k | 4096 | 24.4 | 713.15 | 15.8 | 3.15 | sklearn-lloyd | converged (tol 1e-4) after 28 | 719.94 | 26.8 | 0.957 | -0.94 % | CPU e-means wins (CPU only) |
| random | euclidean | 100k | 16384 | 6.1 | 669.01 | 57.3 | 11.5 | sklearn-lloyd | converged (tol 1e-4) after 19 | 620 | 71.1 | 3.74 | +7.90 % |  |
| random | euclidean | 100k | 65536 | 1.5 | 336.13 | 217 | 43.4 | faiss-lloyd | stopped after 8 of 25 | 245.68 | 363 | 45.4 | +36.81 % |  |
| random | euclidean | 1M | 1024 | 976.6 | 754.51 | 54.9 | 11 | faiss-lloyd | ran all 25 | 755.16 | 180 | 7.2 | -0.09 % | CPU e-means wins (CPU only) |
| random | euclidean | 1M | 4096 | 244.1 | 747.51 | 158 | 31.6 | faiss-lloyd | ran all 25 | 749.74 | 701 | 28 | -0.30 % | CPU e-means wins (CPU only) |
| random | euclidean | 1M | 16384 | 61.0 | 732.03 | 557 | 111 | faiss-lloyd | ran all 25 | 737.29 | 2643 | 106 | -0.71 % | CPU e-means wins (CPU only) |
| random | euclidean | 1M | 65536 | 15.3 | 688.6 | 2140 | 428 | not run | - | - | - | - | - |  |

## Upstream claims, checked

Quoted from `faiss/contrib/e_means/README.md` in the faiss-cpu 1.16.0 wheel (square brackets mark words added here); the measured lines are computed from the tables on this page.

1. > On most [Lloyd's] k-means applications, e-means can achieve the same loss in about 10 times fewer epochs.

   - cohere 100k x 4096 vs `faiss-lloyd` at 25 passes: e-means within 5 passes, pass ratio 5.0-12.5x.
   - cohere 100k x 4096 vs `sklearn-lloyd` at 25 passes: e-means within 2 passes, pass ratio 12.5-25.0x.
   - cohere 1M x 16384 vs `faiss-lloyd` at 25 passes: e-means within 5 passes, pass ratio 5.0-12.5x.
   - random 100k x 4096 vs `faiss-lloyd` at 25 passes: e-means within 2 passes, pass ratio 12.5-25.0x.
   - random 100k x 4096 vs `sklearn-lloyd` at 25 passes: e-means within 2 passes, pass ratio 12.5-25.0x.

2. > A value of 5 is typically sufficient to beat Lloyd's loss at convergence.

   - against scikit-learn `KMeans` run to convergence (tol 1e-4; 100k rows): e-means at 5 passes is lower in 5 of 8 cells; higher at cohere 100k x 65536 +22.17 %, random 100k x 16384 +7.90 %, random 100k x 65536 +36.81 %.
   - against `faiss.Kmeans` at up to 25 passes: e-means at 5 passes is lower in 11 of 14 cells; higher at cohere 100k x 65536 +22.22 %, random 100k x 16384 +7.90 %, random 100k x 65536 +36.81 %.
   - Not checked (no Lloyd run, see Not run): cohere 1M x 65536, random 1M x 65536.

3. > e-means delivers a **~10x speedup in epochs and wall-clock** while achieving **lower loss** compared to Lloyd's k-means

   - CPU, cohere 100k x 4096: e-means reaches `faiss-lloyd`'s 25-pass objective 4.0x faster in wall time.
   - CPU, cohere 100k x 4096: e-means reaches `sklearn-lloyd`'s 25-pass objective 3.8x faster in wall time.
   - CPU, cohere 1M x 16384: e-means reaches `faiss-lloyd`'s 25-pass objective 4.8x faster in wall time.
   - CPU, random 100k x 4096: e-means reaches `faiss-lloyd`'s 25-pass objective 10.7x faster in wall time.
   - CPU, random 100k x 4096: e-means reaches `sklearn-lloyd`'s 25-pass objective 4.1x faster in wall time.
   - Per pass, CPU e-means is not faster than Lloyd (see the s/pass columns); the wall-time gain comes from fewer passes.

4. > GPUs are much faster, so we recommend using them for configurations where n x k > 10^10

   - On this host the GPU already helps below 1e10: smallest gain below 1e10 is 4.1x at random 100k x 1024 (cold: `emeans-gpu-triton-bf16` 1.28 s end-to-end vs 5.21 s).

## Main results

Cold and warm are `median [min-max]` seconds over seeds.

| data | mode | n | k | n x k | method | backend | precision | passes used | cold s | warm s | transfer s | objective | vs faiss | marks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cohere | spherical | 100000 | 1024 | 1.0e8 | emeans-cpu | cpu | fp32 | 5 | 5.63 [5.61-5.66] | 6.4 [5.8-6.49] | - | 0.23717 (n=3) | -0.83 % |  |
| cohere | spherical | 100000 | 1024 | 1.0e8 | emeans-gpu-native-fp32 | gpu-pytorch | fp32 | 5 | 2.19 [2.19-2.2] | 0.269 [0.269-0.27] | 0.0128 | 0.23719 (n=3) | -0.82 % |  |
| cohere | spherical | 100000 | 1024 | 1.0e8 | emeans-gpu-triton-bf16 | gpu-triton | bf16 | 5 | 1.3 [1.29-1.31] | 0.0686 [0.0683-0.069] | 0.0124 | 0.23713 (n=3) | -0.84 % |  |
| cohere | spherical | 100000 | 1024 | 1.0e8 | emeans-gpu-triton-fp32 | gpu-triton | fp32 | 5 | 1.35 [1.34-2.36] | 0.181 [0.181-0.184] | 0.0153 | 0.23717 (n=3) | -0.83 % |  |
| cohere | spherical | 100000 | 1024 | 1.0e8 | faiss-lloyd | lloyd | fp32 | 25 | 18.3 [18.2-19.2] | 19.7 [18.3-20.7] | - | 0.23915 (n=3) | +0.00 % |  |
| cohere | spherical | 100000 | 1024 | 1.0e8 | sklearn-lloyd | lloyd | fp32 | 71 | 17.4 [15.7-18.7] | 17.9 [16.4-18.1] | - | 0.23913 (n=3) | -0.01 % |  |
| cohere | spherical | 100000 | 4096 | 4.1e8 | emeans-cpu | cpu | fp32 | 5 | 17.1 [17.1-17.5] | 17 [17-18.6] | - | 0.20978 (n=3) | -2.12 % |  |
| cohere | spherical | 100000 | 4096 | 4.1e8 | emeans-gpu-native-fp32 | gpu-pytorch | fp32 | 5 | 2.59 [2.51-2.6] | 0.628 [0.56-0.628] | 0.0157 | 0.20985 (n=3) | -2.09 % |  |
| cohere | spherical | 100000 | 4096 | 4.1e8 | emeans-gpu-triton-bf16 | gpu-triton | bf16 | 5 | 1.34 [1.33-1.35] | 0.148 [0.147-0.148] | 0.0156 | 0.20971 (n=3) | -2.15 % |  |
| cohere | spherical | 100000 | 4096 | 4.1e8 | emeans-gpu-triton-fp32 | gpu-triton | fp32 | 5 | 1.79 [1.76-1.79] | 0.633 [0.632-0.636] | 0.0157 | 0.20975 (n=3) | -2.14 % |  |
| cohere | spherical | 100000 | 4096 | 4.1e8 | faiss-lloyd | lloyd | fp32 | 25 | 73.2 [72.7-74] | 74.3 [74.2-75.4] | - | 0.21433 (n=3) | +0.00 % |  |
| cohere | spherical | 100000 | 4096 | 4.1e8 | sklearn-lloyd | lloyd | fp32 | 35 | 35.8 [32.6-37.8] | 35.7 [32.5-37.7] | - | 0.21448 (n=3) | +0.07 % |  |
| cohere | spherical | 100000 | 16384 | 1.6e9 | emeans-cpu | cpu | fp32 | 5 | 61.5 [61.3-62.2] | 62.5 [62.2-62.8] | - | 0.16549 (n=3) | -0.69 % |  |
| cohere | spherical | 100000 | 16384 | 1.6e9 | emeans-gpu-native-fp32 | gpu-pytorch | fp32 | 5 | 4.09 [4.06-4.12] | 2.05 [2.05-2.05] | 0.0192 | 0.16541 (n=3) | -0.74 % |  |
| cohere | spherical | 100000 | 16384 | 1.6e9 | emeans-gpu-triton-bf16 | gpu-triton | bf16 | 5 | 1.56 [1.56-1.58] | 0.368 [0.368-0.37] | 0.0155 | 0.16535 (n=3) | -0.77 % |  |
| cohere | spherical | 100000 | 16384 | 1.6e9 | emeans-gpu-triton-fp32 | gpu-triton | fp32 | 5 | 3.42 [3.41-3.43] | 2.35 [2.35-2.35] | 0.0176 | 0.16526 (n=3) | -0.83 % |  |
| cohere | spherical | 100000 | 16384 | 1.6e9 | faiss-lloyd | lloyd | fp32 | 20 | 230 [225-239] | 228 [221-238] | - | 0.16664 (n=3) | +0.00 % |  |
| cohere | spherical | 100000 | 16384 | 1.6e9 | sklearn-lloyd | lloyd | fp32 | 20 | 81.9 [78-90.4] | - | - | 0.16692 (n=3) | +0.17 % |  |
| cohere | spherical | 100000 | 65536 | 6.6e9 | emeans-cpu | cpu | fp32 | 5 | 233 [233-233] | 233 [232-235] | - | 0.066174 (n=3) | +22.22 % |  |
| cohere | spherical | 100000 | 65536 | 6.6e9 | emeans-gpu-native-fp32 | gpu-pytorch | fp32 | 5 | 9.7 [8.73-9.72] | 7.72 [6.75-7.73] | 0.0218 | 0.066463 (n=3) | +22.76 % |  |
| cohere | spherical | 100000 | 65536 | 6.6e9 | emeans-gpu-triton-bf16 | gpu-triton | bf16 | 5 | 2.56 [2.55-3.25] | 1.4 [1.37-1.56] | 0.0274 | 0.066163 (n=3) | +22.20 % |  |
| cohere | spherical | 100000 | 65536 | 6.6e9 | emeans-gpu-triton-fp32 | gpu-triton | fp32 | 5 | 12.2 [10.9-12.2] | 11.2 [9.84-11.4] | 0.0259 | 0.065477 (n=3) | +20.94 % |  |
| cohere | spherical | 100000 | 65536 | 6.6e9 | faiss-lloyd | lloyd | fp32 | 6 | 272 [227-321] | - | - | 0.054142 (n=3) | +0.00 % |  |
| cohere | spherical | 100000 | 65536 | 6.6e9 | sklearn-lloyd | lloyd | fp32 | 6 | 94.5 [63.9-95.6] | - | - | 0.054165 (n=3) | +0.04 % |  |
| cohere | spherical | 1000000 | 1024 | 1.0e9 | emeans-cpu | cpu | fp32 | 5 | 51.6 [51.6-52.2] | 51.7 [51.1-52.1] | - | 0.23943 (n=3) | -0.22 % |  |
| cohere | spherical | 1000000 | 1024 | 1.0e9 | emeans-gpu-native-fp32 | gpu-pytorch | fp32 | 5 | 4.21 [4.21-4.26] | 2.42 [2.34-2.45] | 0.162 | 0.23947 (n=3) | -0.20 % |  |
| cohere | spherical | 1000000 | 1024 | 1.0e9 | emeans-gpu-triton-bf16 | gpu-triton | bf16 | 5 | 2.84 [2.81-2.88] | 0.383 [0.382-0.393] | 0.154 | 0.23949 (n=3) | -0.19 % |  |
| cohere | spherical | 1000000 | 1024 | 1.0e9 | emeans-gpu-triton-fp32 | gpu-triton | fp32 | 5 | 3.91 [3.31-4.16] | 1.36 [1.36-1.38] | 0.154 | 0.23947 (n=3) | -0.20 % |  |
| cohere | spherical | 1000000 | 1024 | 1.0e9 | faiss-lloyd | lloyd | fp32 | 25 | 175 [175-175] | 176 [176-176] | - | 0.23995 (n=3) | +0.00 % |  |
| cohere | spherical | 1000000 | 4096 | 4.1e9 | emeans-cpu | cpu | fp32 | 5 | 156 [156-157] | 156 [156-157] | - | 0.21664 (n=3) | -0.46 % |  |
| cohere | spherical | 1000000 | 4096 | 4.1e9 | emeans-gpu-native-fp32 | gpu-pytorch | fp32 | 5 | 7.55 [6.82-7.61] | 5.73 [5.04-5.79] | 0.156 | 0.21668 (n=3) | -0.44 % |  |
| cohere | spherical | 1000000 | 4096 | 4.1e9 | emeans-gpu-triton-bf16 | gpu-triton | bf16 | 5 | 3.52 [3.39-3.56] | 0.796 [0.772-0.798] | 0.154 | 0.21663 (n=3) | -0.46 % |  |
| cohere | spherical | 1000000 | 4096 | 4.1e9 | emeans-gpu-triton-fp32 | gpu-triton | fp32 | 5 | 7.43 [7.39-7.71] | 4.81 [4.8-5.09] | 0.124 | 0.21663 (n=3) | -0.46 % |  |
| cohere | spherical | 1000000 | 4096 | 4.1e9 | faiss-lloyd | lloyd | fp32 | 25 | 691 [690-691] | - | - | 0.21764 (n=3) | +0.00 % |  |
| cohere | spherical | 1000000 | 16384 | 1.6e10 (>= 1e10) | emeans-cpu | cpu | fp32 | 5 | 578 [571-580] | - | - | 0.18569 (n=3) | -0.94 % |  |
| cohere | spherical | 1000000 | 16384 | 1.6e10 (>= 1e10) | emeans-gpu-native-fp32 | gpu-pytorch | fp32 | 5 | 20.7 [20.6-20.8] | 18.9 [18.8-18.9] | 0.129 | 0.18573 (n=3) | -0.93 % |  |
| cohere | spherical | 1000000 | 16384 | 1.6e10 (>= 1e10) | emeans-gpu-triton-bf16 | gpu-triton | bf16 | 5 | 5.44 [5.13-5.79] | 2.48 [2.48-2.53] | 0.161 | 0.18551 (n=3) | -1.04 % |  |
| cohere | spherical | 1000000 | 16384 | 1.6e10 (>= 1e10) | emeans-gpu-triton-fp32 | gpu-triton | fp32 | 5 | 22.3 [22.1-22.4] | 20 [19.8-20.3] | 0.157 | 0.18553 (n=3) | -1.03 % |  |
| cohere | spherical | 1000000 | 16384 | 1.6e10 (>= 1e10) | faiss-lloyd | lloyd | fp32 | 25 | 2797 [2773-2878] | - | - | 0.18746 (n=3) | +0.00 % |  |
| cohere | spherical | 1000000 | 65536 | 6.6e10 (>= 1e10) | emeans-cpu | cpu | fp32 | 5 | 2232 [2230-2256] | - | - | 0.15387 (n=3) | - |  |
| cohere | spherical | 1000000 | 65536 | 6.6e10 (>= 1e10) | emeans-gpu-native-fp32 | gpu-pytorch | fp32 | 5 | 71.8 [71.7-71.9] | 70.1 [70.1-70.1] | 0.133 | 0.15389 (n=3) | - |  |
| cohere | spherical | 1000000 | 65536 | 6.6e10 (>= 1e10) | emeans-gpu-triton-bf16 | gpu-triton | bf16 | 5 | 11.8 [11.6-12] | 9.16 [9.03-9.67] | 0.163 | 0.15346 (n=3) | - |  |
| cohere | spherical | 1000000 | 65536 | 6.6e10 (>= 1e10) | emeans-gpu-triton-fp32 | gpu-triton | fp32 | 5 | 81 [79.5-81.2] | 79 [77.4-79] | 0.168 | 0.15345 (n=3) | - |  |
| random | euclidean | 100000 | 1024 | 1.0e8 | emeans-cpu | cpu | fp32 | 5 | 5.21 [5.18-5.22] | 5.1 [5.06-5.22] | - | 744 (n=3) | -0.45 % |  |
| random | euclidean | 100000 | 1024 | 1.0e8 | emeans-gpu-native-fp32 | gpu-pytorch | fp32 | 5 | 2.17 [2.17-2.21] | 0.279 [0.263-0.28] | 0.0129 | 744.03 (n=3) | -0.45 % |  |
| random | euclidean | 100000 | 1024 | 1.0e8 | emeans-gpu-triton-bf16 | gpu-triton | bf16 | 5 | 1.27 [1.26-1.28] | 0.0648 [0.0648-0.065] | 0.0126 | 743.83 (n=3) | -0.47 % |  |
| random | euclidean | 100000 | 1024 | 1.0e8 | emeans-gpu-triton-fp32 | gpu-triton | fp32 | 5 | 1.35 [1.32-1.45] | 0.189 [0.186-0.189] | 0.0126 | 743.81 (n=3) | -0.48 % |  |
| random | euclidean | 100000 | 1024 | 1.0e8 | faiss-lloyd | lloyd | fp32 | 25 | 16.7 [16-16.7] | 17 [17-17.1] | - | 747.37 (n=3) | +0.00 % |  |
| random | euclidean | 100000 | 1024 | 1.0e8 | sklearn-lloyd | lloyd | fp32 | 38 | 9.55 [7.25-11.8] | 9.43 [7.3-11.7] | - | 747.36 (n=3) | -0.00 % |  |
| random | euclidean | 100000 | 4096 | 4.1e8 | emeans-cpu | cpu | fp32 | 5 | 15.8 [15.5-16.4] | 15.8 [15.8-15.8] | - | 713.15 (n=3) | -0.94 % |  |
| random | euclidean | 100000 | 4096 | 4.1e8 | emeans-gpu-native-fp32 | gpu-pytorch | fp32 | 5 | 2.55 [2.48-2.58] | 0.641 [0.583-0.643] | 0.0142 | 713.17 (n=3) | -0.94 % |  |
| random | euclidean | 100000 | 4096 | 4.1e8 | emeans-gpu-triton-bf16 | gpu-triton | bf16 | 5 | 1.35 [1.35-1.38] | 0.141 [0.141-0.142] | 0.0157 | 713.47 (n=3) | -0.90 % |  |
| random | euclidean | 100000 | 4096 | 4.1e8 | emeans-gpu-triton-fp32 | gpu-triton | fp32 | 5 | 1.81 [1.8-1.82] | 0.649 [0.645-0.653] | 0.0129 | 713.5 (n=3) | -0.89 % |  |
| random | euclidean | 100000 | 4096 | 4.1e8 | faiss-lloyd | lloyd | fp32 | 25 | 67.5 [66.6-67.9] | 68.5 [67.9-69.1] | - | 719.94 (n=3) | +0.00 % |  |
| random | euclidean | 100000 | 4096 | 4.1e8 | sklearn-lloyd | lloyd | fp32 | 28 | 26.8 [25.2-33.4] | 26.6 [25-33.1] | - | 719.94 (n=3) | -0.00 % |  |
| random | euclidean | 100000 | 16384 | 1.6e9 | emeans-cpu | cpu | fp32 | 5 | 57.3 [55.6-57.3] | 57.4 [56.5-58] | - | 669.01 (n=3) | +7.90 % |  |
| random | euclidean | 100000 | 16384 | 1.6e9 | emeans-gpu-native-fp32 | gpu-pytorch | fp32 | 5 | 4.13 [4.07-4.14] | 2.06 [2.06-2.06] | 0.0169 | 666.57 (n=3) | +7.51 % |  |
| random | euclidean | 100000 | 16384 | 1.6e9 | emeans-gpu-triton-bf16 | gpu-triton | bf16 | 5 | 1.57 [1.55-1.59] | 0.35 [0.349-0.362] | 0.0178 | 664.89 (n=3) | +7.24 % |  |
| random | euclidean | 100000 | 16384 | 1.6e9 | emeans-gpu-triton-fp32 | gpu-triton | fp32 | 5 | 3.52 [3.52-3.56] | 2.43 [2.42-2.45] | 0.0151 | 666.72 (n=3) | +7.54 % |  |
| random | euclidean | 100000 | 16384 | 1.6e9 | faiss-lloyd | lloyd | fp32 | 20 | 215 [183-242] | 215 [183-238] | - | 620 (n=3) | +0.00 % |  |
| random | euclidean | 100000 | 16384 | 1.6e9 | sklearn-lloyd | lloyd | fp32 | 19 | 71.1 [63.2-74.2] | - | - | 620 (n=3) | -0.00 % |  |
| random | euclidean | 100000 | 65536 | 6.6e9 | emeans-cpu | cpu | fp32 | 5 | 217 [217-218] | 217 [217-218] | - | 336.13 (n=3) | +36.81 % |  |
| random | euclidean | 100000 | 65536 | 6.6e9 | emeans-gpu-native-fp32 | gpu-pytorch | fp32 | 5 | 9.68 [9.68-9.7] | 7.67 [7.67-7.67] | 0.0218 | 335.72 (n=3) | +36.65 % |  |
| random | euclidean | 100000 | 65536 | 6.6e9 | emeans-gpu-triton-bf16 | gpu-triton | bf16 | 5 | 2.54 [2.49-3.14] | 1.32 [1.32-1.32] | 0.0266 | 335.22 (n=3) | +36.45 % |  |
| random | euclidean | 100000 | 65536 | 6.6e9 | emeans-gpu-triton-fp32 | gpu-triton | fp32 | 5 | 11.5 [11.4-11.5] | 10.3 [10.3-10.5] | 0.0276 | 334.9 (n=3) | +36.32 % |  |
| random | euclidean | 100000 | 65536 | 6.6e9 | faiss-lloyd | lloyd | fp32 | 8 | 363 [300-381] | - | - | 245.68 (n=3) | +0.00 % |  |
| random | euclidean | 100000 | 65536 | 6.6e9 | sklearn-lloyd | lloyd | fp32 | 7 | 118 [104-118] | - | - | 245.68 (n=3) | +0.00 % |  |
| random | euclidean | 1000000 | 1024 | 1.0e9 | emeans-cpu | cpu | fp32 | 5 | 54.9 [54.1-55.1] | 54.9 [54.9-56.2] | - | 754.51 (n=3) | -0.09 % |  |
| random | euclidean | 1000000 | 1024 | 1.0e9 | emeans-gpu-native-fp32 | gpu-pytorch | fp32 | 5 | 4.38 [4.37-4.39] | 2.61 [2.59-2.61] | 0.158 | 754.51 (n=3) | -0.09 % |  |
| random | euclidean | 1000000 | 1024 | 1.0e9 | emeans-gpu-triton-bf16 | gpu-triton | bf16 | 5 | 3.26 [2.93-3.5] | 0.384 [0.381-0.467] | 0.157 | 754.5 (n=3) | -0.09 % |  |
| random | euclidean | 1000000 | 1024 | 1.0e9 | emeans-gpu-triton-fp32 | gpu-triton | fp32 | 5 | 3.53 [3.43-4.2] | 1.42 [1.31-1.46] | 0.153 | 754.5 (n=3) | -0.09 % |  |
| random | euclidean | 1000000 | 1024 | 1.0e9 | faiss-lloyd | lloyd | fp32 | 25 | 180 [177-181] | 179 [177-181] | - | 755.16 (n=3) | +0.00 % |  |
| random | euclidean | 1000000 | 4096 | 4.1e9 | emeans-cpu | cpu | fp32 | 5 | 158 [149-159] | 161 [152-162] | - | 747.51 (n=3) | -0.30 % |  |
| random | euclidean | 1000000 | 4096 | 4.1e9 | emeans-gpu-native-fp32 | gpu-pytorch | fp32 | 5 | 7.69 [7.65-7.76] | 5.92 [5.92-5.93] | 0.156 | 747.49 (n=3) | -0.30 % |  |
| random | euclidean | 1000000 | 4096 | 4.1e9 | emeans-gpu-triton-bf16 | gpu-triton | bf16 | 5 | 3.24 [2.84-3.83] | 0.776 [0.77-0.806] | 0.154 | 747.41 (n=3) | -0.31 % |  |
| random | euclidean | 1000000 | 4096 | 4.1e9 | emeans-gpu-triton-fp32 | gpu-triton | fp32 | 5 | 7.75 [7.59-7.88] | 5.05 [5.04-5.15] | 0.124 | 747.42 (n=3) | -0.31 % |  |
| random | euclidean | 1000000 | 4096 | 4.1e9 | faiss-lloyd | lloyd | fp32 | 25 | 701 [689-715] | - | - | 749.74 (n=3) | +0.00 % |  |
| random | euclidean | 1000000 | 16384 | 1.6e10 (>= 1e10) | emeans-cpu | cpu | fp32 | 5 | 557 [556-558] | - | - | 732.03 (n=3) | -0.71 % |  |
| random | euclidean | 1000000 | 16384 | 1.6e10 (>= 1e10) | emeans-gpu-native-fp32 | gpu-pytorch | fp32 | 5 | 20.9 [20.8-21] | 19.1 [19.1-19.1] | 0.129 | 732.01 (n=3) | -0.72 % |  |
| random | euclidean | 1000000 | 16384 | 1.6e10 (>= 1e10) | emeans-gpu-triton-bf16 | gpu-triton | bf16 | 5 | 5.07 [4.95-5.2] | 2.45 [2.45-2.45] | 0.126 | 731.92 (n=3) | -0.73 % |  |
| random | euclidean | 1000000 | 16384 | 1.6e10 (>= 1e10) | emeans-gpu-triton-fp32 | gpu-triton | fp32 | 5 | 23.6 [23-23.9] | 21 [20.9-21.1] | 0.156 | 731.89 (n=3) | -0.73 % |  |
| random | euclidean | 1000000 | 16384 | 1.6e10 (>= 1e10) | faiss-lloyd | lloyd | fp32 | 25 | 2643 [2641-2652] | - | - | 737.29 (n=3) | +0.00 % |  |
| random | euclidean | 1000000 | 65536 | 6.6e10 (>= 1e10) | emeans-cpu | cpu | fp32 | 5 | 2140 [2136-2165] | - | - | 688.6 (n=3) | - |  |
| random | euclidean | 1000000 | 65536 | 6.6e10 (>= 1e10) | emeans-gpu-native-fp32 | gpu-pytorch | fp32 | 5 | 63.4 [63.4-72.2] | 61.8 [61.8-70.6] | 0.133 | 688.64 (n=3) | - |  |
| random | euclidean | 1000000 | 65536 | 6.6e10 (>= 1e10) | emeans-gpu-triton-bf16 | gpu-triton | bf16 | 5 | 11.6 [11.5-12.1] | 9.09 [8.94-9.1] | 0.137 | 689.56 (n=3) | - |  |
| random | euclidean | 1000000 | 65536 | 6.6e10 (>= 1e10) | emeans-gpu-triton-fp32 | gpu-triton | fp32 | 5 | 85.4 [83.7-85.9] | 83.5 [82-84.6] | 0.167 | 689.59 (n=3) | - |  |

## Where the GPU does not help / where CPU e-means wins

No cell carries `GPU does not help` or `CPU e-means wins`.

- The GPU helps in every main cell measured: the best GPU e-means run (end-to-end, transfer included) is faster than CPU e-means (cold in all 16 cells, warm in all 12 cells that have a CPU warm time), including the smallest n x k (1.0e8). Cells without a CPU warm time have no warm comparison.
- Smallest GPU speedup over CPU e-means: 4.1x at random 100k x 1024 (cold: `emeans-gpu-triton-bf16` 1.28 s end-to-end vs 5.21 s).
- Largest: 187.0x at cohere 1M x 65536 (cold: `emeans-gpu-triton-bf16` 11.9 s end-to-end vs 2232 s), BF16 on the GPU against FP32 on the CPU.
- Per GPU method at cohere 1M x 65536 (cold, end-to-end, CPU e-means 2232 s), FP32 against FP32: `emeans-gpu-native-fp32` 31.1x (71.9 s), `emeans-gpu-triton-fp32` 27.5x (81.1 s); `emeans-gpu-triton-bf16` 187.0x (11.9 s), BF16 on the GPU against FP32 on the CPU.
- CPU e-means is never the fastest method here, because a GPU e-means row is in every cell; `CPU e-means wins` therefore never applies on this host.
- Without a GPU, `CPU e-means wins (CPU only)` in 11 of 14 comparable main cells (2 have no Lloyd run): CPU e-means finishes sooner than every CPU Lloyd run with an objective within 0.5 % of the best one: cohere 100k x 1024, cohere 100k x 4096, cohere 100k x 16384, cohere 1M x 1024, cohere 1M x 4096, cohere 1M x 16384, random 100k x 1024, random 100k x 4096, random 1M x 1024, random 1M x 4096, random 1M x 16384.
  - cohere: 6 of 7 comparable main cells.
  - random: 5 of 7 comparable main cells.
- Lloyd's k-means has the better objective at: cohere 100k x 65536 (+22.22 %, degenerate: 1.5 rows per centroid); random 100k x 16384 (+7.90 %, reported as found; cohere at the same size: -0.69 %); random 100k x 65536 (+36.81 %, degenerate: 1.5 rows per centroid).
- No Lloyd run, so no comparison: cohere 1M x 65536, random 1M x 65536 (see Not run).

## GPU engines

In the main tables and the pass sweep, the Triton rows (`emeans-gpu-triton-fp32`, `emeans-gpu-triton-bf16`) ran on `emeans-rocm` 0.2.6 from PyPI on 2026-11-27, and so did the precision study, with `unused_threshold=0.1` passed explicitly (mass-based, the default of 0.2.5 and of stock faiss 1.16.0; the default of 0.2.6 itself is cost-based revival and is not used here). The native rows (`emeans-gpu-native-fp32`) ran on 2026-11-22 on the stock e-means engine of faiss-cpu 1.16.0 through plain PyTorch (recorded as `faiss-cpu`). These records are kept in `results/speed-emeans-rocm-0.2.6.jsonl` (Triton) and `results/speed-pre-emeans-core.jsonl` (native GPU and CPU). The current versions, `emeans-rocm` 0.2.16 and faiss-cpu 1.16.1 through emeans-core 0.2.6, are in the spot check and in the defaults section; the precision study was not rerun on them. The 0.2.5 records are kept in `results/speed-emeans-rocm-0.2.5.jsonl` and `results/precision-emeans-rocm-0.2.5.jsonl` and are compared with the 0.2.6 records below.

Largest cell, cohere (spherical) 1M x 65536, cold medians over seeds:

| method | backend | precision | passes | cold s | end-to-end s | objective [min-max] |
|---|---|---|---|---|---|---|
| emeans-cpu | cpu | fp32 | 5 | 2232 | 2232 | 0.15387 [0.15384-0.15388] |
| emeans-gpu-native-fp32 | gpu-pytorch | fp32 | 5 | 71.8 | 71.9 | 0.15389 [0.15387-0.1539] |
| emeans-gpu-triton-bf16 | gpu-triton | bf16 | 5 | 11.8 | 11.9 | 0.15346 [0.15343-0.15347] |
| emeans-gpu-triton-fp32 | gpu-triton | fp32 | 5 | 81 | 81.1 | 0.15345 [0.15344-0.15349] |

Native FP32 is faster than Triton FP32 (warm, end-to-end) in 10 of 16 main cells: cohere 100k x 4096, cohere 100k x 16384, cohere 100k x 65536, cohere 1M x 16384, cohere 1M x 65536, random 100k x 4096, random 100k x 16384, random 100k x 65536, random 1M x 16384, random 1M x 65536.

## Spot check on current versions

The published records above (and the pass sweep) were made with older versions, named per method in the header. 8 main settings (cohere, seed 0) were run again on 2026-12-11 and 2026-12-12 with emeans-core 0.2.6, faiss-cpu 1.16.1 and emeans-rocm 0.2.16, from the same starting centroids. The table compares each rerun with the published record of the same method, cell and seed; it has one seed per cell, so it shows no spread. Times are end to end (the host-to-device copy included), as factors of the published time.

| data | n x k | n x k value | method | objective published | objective rerun | change | cold s published | cold s rerun | cold factor | warm s published | warm s rerun | warm factor |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cohere | 100000 x 1024 | 1.0e8 | emeans-cpu | 0.23714 | 0.23702 | -0.05 % | 5.66 | 3.9 | x0.69 | 6.49 | 3.93 | x0.61 |
| cohere | 100000 x 1024 | 1.0e8 | emeans-gpu-native-fp32 | 0.23723 | 0.23715 | -0.04 % | 2.21 | 2.62 | x1.19 | 0.283 | 0.478 | x1.69 |
| cohere | 100000 x 1024 | 1.0e8 | emeans-gpu-triton-bf16 | 0.23713 | 0.23713 | +0.00 % | 1.32 | 1.44 | x1.09 | 0.0813 | 0.0851 | x1.05 |
| cohere | 100000 x 1024 | 1.0e8 | emeans-gpu-triton-fp32 | 0.23718 | 0.23718 | +0.00 % | 2.38 | 1.52 | x0.64 | 0.196 | 0.197 | x1.00 |
| cohere | 100000 x 4096 | 4.1e8 | emeans-cpu | 0.20978 | 0.20972 | -0.03 % | 17.5 | 14.6 | x0.83 | 18.6 | 14.5 | x0.78 |
| cohere | 100000 x 4096 | 4.1e8 | emeans-gpu-native-fp32 | 0.20979 | 0.20975 | -0.02 % | 2.62 | 3.01 | x1.15 | 0.644 | 0.89 | x1.38 |
| cohere | 100000 x 4096 | 4.1e8 | emeans-gpu-triton-bf16 | 0.20962 | 0.20962 | +0.00 % | 1.36 | 1.49 | x1.09 | 0.163 | 0.168 | x1.03 |
| cohere | 100000 x 4096 | 4.1e8 | emeans-gpu-triton-fp32 | 0.20962 | 0.20962 | +0.00 % | 1.8 | 1.95 | x1.08 | 0.648 | 0.654 | x1.01 |
| cohere | 100000 x 16384 | 1.6e9 | emeans-cpu | 0.16549 | 0.16514 | -0.21 % | 61.5 | 60 | x0.97 | 62.5 | 60.2 | x0.96 |
| cohere | 100000 x 16384 | 1.6e9 | emeans-gpu-native-fp32 | 0.16541 | 0.16523 | -0.11 % | 4.11 | 4.64 | x1.13 | 2.07 | 2.44 | x1.18 |
| cohere | 100000 x 16384 | 1.6e9 | emeans-gpu-triton-bf16 | 0.16535 | 0.16535 | +0.00 % | 1.57 | 1.69 | x1.07 | 0.386 | 0.394 | x1.02 |
| cohere | 100000 x 16384 | 1.6e9 | emeans-gpu-triton-fp32 | 0.16522 | 0.16522 | +0.00 % | 3.45 | 3.61 | x1.05 | 2.36 | 2.38 | x1.01 |
| cohere | 100000 x 65536 | 6.6e9 | emeans-cpu | 0.066174 | 0.065316 | -1.30 % | 233 | 230 | x0.98 | 232 | 229 | x0.99 |
| cohere | 100000 x 65536 | 6.6e9 | emeans-gpu-native-fp32 | 0.066463 | 0.065365 | -1.65 % | 9.74 | 10.7 | x1.10 | 7.75 | 8.55 | x1.10 |
| cohere | 100000 x 65536 | 6.6e9 | emeans-gpu-triton-bf16 | 0.066063 | 0.066063 | +0.00 % | 2.59 | 2.69 | x1.04 | 1.4 | 1.43 | x1.02 |
| cohere | 100000 x 65536 | 6.6e9 | emeans-gpu-triton-fp32 | 0.06537 | 0.06537 | +0.00 % | 10.9 | 11.1 | x1.02 | 9.87 | 11.3 | x1.15 |
| cohere | 1000000 x 1024 | 1.0e9 | emeans-cpu | 0.23941 | 0.23944 | +0.01 % | 51.6 | 35.7 | x0.69 | 51.1 | 36.5 | x0.71 |
| cohere | 1000000 x 1024 | 1.0e9 | emeans-gpu-native-fp32 | 0.23948 | 0.2395 | +0.01 % | 4.38 | 6.29 | x1.44 | 2.61 | 4.31 | x1.65 |
| cohere | 1000000 x 1024 | 1.0e9 | emeans-gpu-triton-bf16 | 0.23942 | 0.23942 | +0.00 % | 3.04 | 1.89 | x0.62 | 0.536 | 0.566 | x1.06 |
| cohere | 1000000 x 1024 | 1.0e9 | emeans-gpu-triton-fp32 | 0.23949 | 0.23949 | +0.00 % | 3.46 | 2.95 | x0.85 | 1.51 | 1.55 | x1.02 |
| cohere | 1000000 x 4096 | 4.1e9 | emeans-cpu | 0.2166 | 0.21659 | +0.00 % | 157 | 137 | x0.88 | 156 | 138 | x0.88 |
| cohere | 1000000 x 4096 | 4.1e9 | emeans-gpu-native-fp32 | 0.21669 | 0.2166 | -0.04 % | 7.71 | 9.92 | x1.29 | 5.89 | 7.87 | x1.34 |
| cohere | 1000000 x 4096 | 4.1e9 | emeans-gpu-triton-bf16 | 0.21664 | 0.21664 | +0.00 % | 3.55 | 2.27 | x0.64 | 0.952 | 0.967 | x1.02 |
| cohere | 1000000 x 4096 | 4.1e9 | emeans-gpu-triton-fp32 | 0.21663 | 0.21663 | +0.00 % | 7.56 | 6.26 | x0.83 | 4.92 | 5.04 | x1.02 |
| cohere | 1000000 x 16384 | 1.6e10 (>= 1e10) | emeans-cpu | 0.18569 | 0.18551 | -0.10 % | 571 | 597 | x1.04 | - | - | - |
| cohere | 1000000 x 16384 | 1.6e10 (>= 1e10) | emeans-gpu-native-fp32 | 0.18564 | 0.18547 | -0.09 % | 20.9 | 21.3 | x1.02 | 19 | 19.2 | x1.01 |
| cohere | 1000000 x 16384 | 1.6e10 (>= 1e10) | emeans-gpu-triton-bf16 | 0.18541 | 0.18541 | +0.00 % | 5.31 | 3.92 | x0.74 | 2.66 | 2.66 | x1.00 |
| cohere | 1000000 x 16384 | 1.6e10 (>= 1e10) | emeans-gpu-triton-fp32 | 0.18546 | 0.18546 | +0.00 % | 22.5 | 21.1 | x0.94 | 20.5 | 20 | x0.98 |
| cohere | 1000000 x 65536 | 6.6e10 (>= 1e10) | emeans-cpu | 0.15384 | 0.15344 | -0.26 % | 2256 | 2240 | x0.99 | - | - | - |
| cohere | 1000000 x 65536 | 6.6e10 (>= 1e10) | emeans-gpu-native-fp32 | 0.15389 | 0.15349 | -0.26 % | 72.1 | 75.3 | x1.04 | 70.3 | 73.2 | x1.04 |
| cohere | 1000000 x 65536 | 6.6e10 (>= 1e10) | emeans-gpu-triton-bf16 | 0.15347 | 0.15347 | +0.00 % | 12.2 | 10.5 | x0.86 | 9.84 | 9.19 | x0.93 |
| cohere | 1000000 x 65536 | 6.6e10 (>= 1e10) | emeans-gpu-triton-fp32 | 0.15349 | 0.15349 | +0.00 % | 81.1 | 78.6 | x0.97 | 79.2 | 77.5 | x0.98 |

- `emeans-cpu`: objective change, median -0.08 (-1.30 to +0.01) %; cold time, median factor 0.93 (0.69 to 1.04); warm time, median factor 0.83 (0.61 to 0.99).
- `emeans-gpu-native-fp32`: objective change, median -0.07 (-1.65 to +0.01) %; cold time, median factor 1.14 (1.02 to 1.44); warm time, median factor 1.26 (1.01 to 1.69).
- `emeans-gpu-triton-bf16`: objective change, median +0.00 (+0.00 to +0.00) %; cold time, median factor 0.95 (0.62 to 1.09); warm time, median factor 1.02 (0.93 to 1.06).
- `emeans-gpu-triton-fp32`: objective change, median +0.00 (+0.00 to +0.00) %; cold time, median factor 0.95 (0.64 to 1.08); warm time, median factor 1.01 (0.98 to 1.15).
- Against Lloyd's k-means (published baselines, not rerun), CPU e-means at 5 passes has the lower objective in 6 of 7 rerun cells that have a Lloyd run; Lloyd is better at cohere 100000 x 65536 (+20.64 %).
- Native FP32 is faster than Triton FP32 (warm, end to end) in 3 of the 8 rerun cells (100000 x 65536, 1000000 x 16384, 1000000 x 65536); in the published records of the same cells and seeds it was 5.

Between the two runs the package moved from its own e-means backend to emeans-core, faiss-cpu went from 1.16.0 to 1.16.1 and `emeans-rocm` from 0.2.6 to 0.2.16. A difference on the GPU can therefore come from the new `emeans-rocm` version as well as from the move to emeans-core; the table does not separate them. The lower objective at 100000 x 65536 on the CPU comes from faiss-cpu 1.16.1, which places revived centroids differently: a direct faiss run with the same seed and the same `unused_threshold=0.1` gives nearly the same objective as the rerun, 0.06534 against 0.06532 (seed 0, `results/threshold-check.jsonl`). That cell has about 1.5 rows per centroid, where revival matters most. The CPU times are mostly shorter than the published ones, most at k = 1024; the cause was not looked into.

Warm GPU times of the spot check and of the defaults grid: the host-to-device copy added to them is the copy of the cold fit, because the copy of the warm fit was not saved. That copy is at most 26 % of a warm time in a row (Triton BF16, 100000 x 100, 5 passes) and under 10 % in most rows, so the warm times are off by less than that wherever the warm copy was the shorter one. Cold times, objectives and the published figures of November 2026 are not affected. The recording is fixed for later runs; these cells were not rerun (owner, 2026-12-12).

Native FP32 is slower on the current versions, most at small k. The cause is faiss-cpu 1.16.1, not emeans-core: direct faiss calls without emeans-core show it too (warm, 1.16.0 -> 1.16.1: 0.27 -> 0.45 s at 100000 x 1024, 2.45 -> 4.28 s at 1000000 x 1024, 5.74 -> 7.67 s at 1000000 x 4096). faiss 1.16.1 keeps statistics for placing revived centroids, which costs a second accumulation per batch on the plain PyTorch path; with that tracking switched off, 1.16.1 was as fast as 1.16.0 (1000000 x 1024 and x 16384). In return the objective was 0.05 % and 0.10 % lower at those two sizes (one seed). The Triton kernels do this in one step and did not slow down the same way. The direct faiss figures in this paragraph were measured by hand and have no committed records; the spot check above, which compares the whole packages, has objective changes of +0.01 % and -0.09 % at those two sizes.

Revival rule: emeans-core 0.2.6 passes `unused_threshold=0.1` (mass-based revival), and every e-means figure on this page was made with mass-based revival. faiss-cpu 1.16.1 also added a cost-based revival rule as its default (`unused_threshold=None`). Over 67 CPU pairs with the same starts (`results/threshold-check.jsonl`, faiss called directly, up to 3 seeds, 5 and 20 passes) it gave no consistent gain: the objective was 0.6 to 0.9 % lower at Cohere 100000 x 4096, but 0.6 % higher at Cohere 100000 x 16384 and 0.2 to 0.8 % higher at 10000 x 1000 (both data sets). The exception is Cohere 100000 x 65536, where it was 5.8 to 6.1 % lower in about the same time. No other size that close to one row per centroid was measured. The package keeps 0.1 (owner, 2026-12-12).

## Defaults: Haystack vs emeans-core

Decision (owner, 2026-12-12): emeans-haystack 0.2.0 ships `nepochs=None` (20 passes when n x k is at most 1e7, otherwise 5), seeding by sampling rows, and `gpu_threshold` = 1e7 in the fitter and the clusterer. Up to 0.1.3 it was 5 passes and 1e10; the seeding is unchanged, and a new `init` parameter offers k-means++. The passes rest on the setting `p20-sample` at the small sizes, whose objective is lower than that of `haystack` in the median of every row of `The three effects`. The seeding rests on `p5-kpp` and `core`: k-means++ gives no consistent gain and costs the most time on the GPU. The GPU limit rests on `Where the GPU starts to pay` and on the cold times of `p20-sample` at n x k = 1.0e7, where emeans-rocm beats the CPU and the stock engine does not; loading PyTorch is not in these times and comes on top in a new process. No figure was rerun for this choice: every benchmark run states its passes, seeding and device.

Two default sets are compared. The Haystack set is what `EmeansFitter` and the clusterer did without options up to 0.1.3: 5 passes, seeding by sampling rows, and the GPU only when n x k is at least `gpu_threshold` = 1e10. The emeans-core set is what `emeans_core` does with its own defaults: `nepochs=None` and `init="auto"`, which is 20 passes with k-means++ seeding when n x k is at most 1e7 and 5 passes with sampled seeding above it, and the GPU from n x k = 1e6. `precision="auto"` is kept in both sets, so the default GPU path is `emeans-gpu-triton-bf16`.

At the existing sizes (8 (n, k) pairs, n x k from 1.0e8 to 6.6e10 (>= 1e10)) both sets run 5 passes with sampled seeding, so they differ only in the device: Haystack uses the CPU for 6 of the 8 pairs and the GPU for the 2 at or above 1e10; emeans-core uses the GPU for all of them.

At the small sizes (1000 x 32, 10000 x 100, 10000 x 1000, 100000 x 100; up to 10 seeds) every setting is run with its own seeding. Four settings are measured: `haystack` (5 passes, sample), `p20-sample` (20 passes, sample), `p5-kpp` (5 passes, k-means++) and `core` (the emeans-core defaults). The three differences from `haystack` separate the effect of the passes, of the seeding and of both.

### Existing sizes

Objective and times are `median [min-max]` over seeds. GPU times are end to end (fit plus host-to-device copy). `ARI vs CPU run` is the ARI between the CPU fit and this fit of the same seed; the CPU row shows it against `emeans-gpu-triton-bf16`. `ARI between seeds` is the reference: the ARI between two seeds of this method. These rows are the spot check (cohere only, one seed), so they show no spread and no ARI between seeds.

| data | n x k | n x k value | method | used by | passes | objective | change vs Haystack set (%) | cold s | warm s | ARI vs CPU run | ARI between seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cohere | 100000 x 1024 | 1.0e8 | `emeans-cpu` | Haystack | 5 | 0.237 [0.237-0.237] | - | 3.9 [3.9-3.9] | 3.93 [3.93-3.93] | 0.381 [0.381-0.381] | - |
| cohere | 100000 x 1024 | 1.0e8 | `emeans-gpu-native-fp32` | - | 5 | 0.237 [0.237-0.237] | +0.05 [+0.05 to +0.05] | 2.62 [2.62-2.62] | 0.478 [0.478-0.478] | 0.394 [0.394-0.394] | - |
| cohere | 100000 x 1024 | 1.0e8 | `emeans-gpu-triton-fp32` | - | 5 | 0.237 [0.237-0.237] | +0.07 [+0.07 to +0.07] | 1.52 [1.52-1.52] | 0.197 [0.197-0.197] | 0.391 [0.391-0.391] | - |
| cohere | 100000 x 1024 | 1.0e8 | `emeans-gpu-triton-bf16` (default GPU path) | emeans-core | 5 | 0.237 [0.237-0.237] | +0.05 [+0.05 to +0.05] | 1.44 [1.44-1.44] | 0.0851 [0.0851-0.0851] | 0.381 [0.381-0.381] | - |
| cohere | 100000 x 4096 | 4.1e8 | `emeans-cpu` | Haystack | 5 | 0.21 [0.21-0.21] | - | 14.6 [14.6-14.6] | 14.5 [14.5-14.5] | 0.265 [0.265-0.265] | - |
| cohere | 100000 x 4096 | 4.1e8 | `emeans-gpu-native-fp32` | - | 5 | 0.21 [0.21-0.21] | +0.01 [+0.01 to +0.01] | 3.01 [3.01-3.01] | 0.89 [0.89-0.89] | 0.258 [0.258-0.258] | - |
| cohere | 100000 x 4096 | 4.1e8 | `emeans-gpu-triton-fp32` | - | 5 | 0.21 [0.21-0.21] | -0.05 [-0.05 to -0.05] | 1.95 [1.95-1.95] | 0.654 [0.654-0.654] | 0.259 [0.259-0.259] | - |
| cohere | 100000 x 4096 | 4.1e8 | `emeans-gpu-triton-bf16` (default GPU path) | emeans-core | 5 | 0.21 [0.21-0.21] | -0.05 [-0.05 to -0.05] | 1.49 [1.49-1.49] | 0.168 [0.168-0.168] | 0.265 [0.265-0.265] | - |
| cohere | 100000 x 16384 | 1.6e9 | `emeans-cpu` | Haystack | 5 | 0.165 [0.165-0.165] | - | 60 [60-60] | 60.2 [60.2-60.2] | 0.168 [0.168-0.168] | - |
| cohere | 100000 x 16384 | 1.6e9 | `emeans-gpu-native-fp32` | - | 5 | 0.165 [0.165-0.165] | +0.05 [+0.05 to +0.05] | 4.64 [4.64-4.64] | 2.44 [2.44-2.44] | 0.169 [0.169-0.169] | - |
| cohere | 100000 x 16384 | 1.6e9 | `emeans-gpu-triton-fp32` | - | 5 | 0.165 [0.165-0.165] | +0.05 [+0.05 to +0.05] | 3.61 [3.61-3.61] | 2.38 [2.38-2.38] | 0.168 [0.168-0.168] | - |
| cohere | 100000 x 16384 | 1.6e9 | `emeans-gpu-triton-bf16` (default GPU path) | emeans-core | 5 | 0.165 [0.165-0.165] | +0.13 [+0.13 to +0.13] | 1.69 [1.69-1.69] | 0.394 [0.394-0.394] | 0.168 [0.168-0.168] | - |
| cohere | 100000 x 65536 | 6.6e9 | `emeans-cpu` | Haystack | 5 | 0.0653 [0.0653-0.0653] | - | 230 [230-230] | 229 [229-229] | 0.084 [0.084-0.084] | - |
| cohere | 100000 x 65536 | 6.6e9 | `emeans-gpu-native-fp32` | - | 5 | 0.0654 [0.0654-0.0654] | +0.07 [+0.07 to +0.07] | 10.7 [10.7-10.7] | 8.55 [8.55-8.55] | 0.085 [0.085-0.085] | - |
| cohere | 100000 x 65536 | 6.6e9 | `emeans-gpu-triton-fp32` | - | 5 | 0.0654 [0.0654-0.0654] | +0.08 [+0.08 to +0.08] | 11.1 [11.1-11.1] | 11.3 [11.3-11.3] | 0.085 [0.085-0.085] | - |
| cohere | 100000 x 65536 | 6.6e9 | `emeans-gpu-triton-bf16` (default GPU path) | emeans-core | 5 | 0.0661 [0.0661-0.0661] | +1.14 [+1.14 to +1.14] | 2.69 [2.69-2.69] | 1.43 [1.43-1.43] | 0.084 [0.084-0.084] | - |
| cohere | 1000000 x 1024 | 1.0e9 | `emeans-cpu` | Haystack | 5 | 0.239 [0.239-0.239] | - | 35.7 [35.7-35.7] | 36.5 [36.5-36.5] | 0.534 [0.534-0.534] | - |
| cohere | 1000000 x 1024 | 1.0e9 | `emeans-gpu-native-fp32` | - | 5 | 0.239 [0.239-0.239] | +0.02 [+0.02 to +0.02] | 6.29 [6.29-6.29] | 4.31 [4.31-4.31] | 0.515 [0.515-0.515] | - |
| cohere | 1000000 x 1024 | 1.0e9 | `emeans-gpu-triton-fp32` | - | 5 | 0.239 [0.239-0.239] | +0.02 [+0.02 to +0.02] | 2.95 [2.95-2.95] | 1.55 [1.55-1.55] | 0.520 [0.520-0.520] | - |
| cohere | 1000000 x 1024 | 1.0e9 | `emeans-gpu-triton-bf16` (default GPU path) | emeans-core | 5 | 0.239 [0.239-0.239] | -0.01 [-0.01 to -0.01] | 1.89 [1.89-1.89] | 0.566 [0.566-0.566] | 0.534 [0.534-0.534] | - |
| cohere | 1000000 x 4096 | 4.1e9 | `emeans-cpu` | Haystack | 5 | 0.217 [0.217-0.217] | - | 137 [137-137] | 138 [138-138] | 0.458 [0.458-0.458] | - |
| cohere | 1000000 x 4096 | 4.1e9 | `emeans-gpu-native-fp32` | - | 5 | 0.217 [0.217-0.217] | +0.00 [+0.00 to +0.00] | 9.92 [9.92-9.92] | 7.87 [7.87-7.87] | 0.460 [0.460-0.460] | - |
| cohere | 1000000 x 4096 | 4.1e9 | `emeans-gpu-triton-fp32` | - | 5 | 0.217 [0.217-0.217] | +0.02 [+0.02 to +0.02] | 6.26 [6.26-6.26] | 5.04 [5.04-5.04] | 0.464 [0.464-0.464] | - |
| cohere | 1000000 x 4096 | 4.1e9 | `emeans-gpu-triton-bf16` (default GPU path) | emeans-core | 5 | 0.217 [0.217-0.217] | +0.02 [+0.02 to +0.02] | 2.27 [2.27-2.27] | 0.967 [0.967-0.967] | 0.458 [0.458-0.458] | - |
| cohere | 1000000 x 16384 | 1.6e10 (>= 1e10) | `emeans-cpu` | - | 5 | 0.186 [0.186-0.186] | +0.06 [+0.06 to +0.06] | 597 [597-597] | - | 0.496 [0.496-0.496] | - |
| cohere | 1000000 x 16384 | 1.6e10 (>= 1e10) | `emeans-gpu-native-fp32` | - | 5 | 0.185 [0.185-0.185] | +0.03 [+0.03 to +0.03] | 21.3 [21.3-21.3] | 19.2 [19.2-19.2] | 0.494 [0.494-0.494] | - |
| cohere | 1000000 x 16384 | 1.6e10 (>= 1e10) | `emeans-gpu-triton-fp32` | - | 5 | 0.185 [0.185-0.185] | +0.03 [+0.03 to +0.03] | 21.1 [21.1-21.1] | 20 [20-20] | 0.495 [0.495-0.495] | - |
| cohere | 1000000 x 16384 | 1.6e10 (>= 1e10) | `emeans-gpu-triton-bf16` (default GPU path) | both (same fit) | 5 | 0.185 [0.185-0.185] | - | 3.92 [3.92-3.92] | 2.66 [2.66-2.66] | 0.496 [0.496-0.496] | - |
| cohere | 1000000 x 65536 | 6.6e10 (>= 1e10) | `emeans-cpu` | - | 5 | 0.153 [0.153-0.153] | -0.02 [-0.02 to -0.02] | 2240 [2240-2240] | - | 0.406 [0.406-0.406] | - |
| cohere | 1000000 x 65536 | 6.6e10 (>= 1e10) | `emeans-gpu-native-fp32` | - | 5 | 0.153 [0.153-0.153] | +0.01 [+0.01 to +0.01] | 75.3 [75.3-75.3] | 73.2 [73.2-73.2] | 0.406 [0.406-0.406] | - |
| cohere | 1000000 x 65536 | 6.6e10 (>= 1e10) | `emeans-gpu-triton-fp32` | - | 5 | 0.153 [0.153-0.153] | +0.01 [+0.01 to +0.01] | 78.6 [78.6-78.6] | 77.5 [77.5-77.5] | 0.406 [0.406-0.406] | - |
| cohere | 1000000 x 65536 | 6.6e10 (>= 1e10) | `emeans-gpu-triton-bf16` (default GPU path) | both (same fit) | 5 | 0.153 [0.153-0.153] | - | 10.5 [10.5-10.5] | 9.19 [9.19-9.19] | 0.406 [0.406-0.406] | - |

At n x k of 1e10 or more both default sets use the GPU and run the same fit; the rows marked `both (same fit)` (cohere 1000000 x 16384, cohere 1000000 x 65536) therefore show one comparison, not two.

### Small sizes

One table per data set. The change is the median of the per-seed changes against `haystack` with the same method and seed, with its range. `worse seeds` counts the seeds whose objective is higher than that of `haystack`. Times are `median [min-max]` seconds over seeds; GPU times include the host-to-device copy. The training time is the fit without k-means++ seeding.

#### cohere

Cohere carries the conclusions; random data is beside it.

| n x k | method | setting | passes | seeding | objective | change vs haystack (%) | worse seeds | cold s | warm s | training s without seeding | ARI vs haystack | ARI between seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1000 x 32 | `emeans-cpu` | haystack | 5 | sample | 0.278 [0.277-0.28] | - | - | 0.0185 [0.0174-0.025] | 0.0164 [0.0159-0.0216] | 0.0175 | - | 0.313 [0.253-0.438] |
| 1000 x 32 | `emeans-cpu` | p20-sample | 20 | sample | 0.277 [0.276-0.278] | -0.53 [-1.09 to +0.28] | 1/10 | 0.0392 [0.0384-0.0419] | 0.037 [0.0358-0.0374] | 0.0382 | 0.352 [0.299-0.404] | 0.361 [0.303-0.455] |
| 1000 x 32 | `emeans-cpu` | p5-kpp | 5 | k-means++ | 0.278 [0.277-0.279] | -0.01 [-0.60 to +0.56] | 5/10 | 0.0217 [0.0203-0.0224] | 0.0194 [0.0188-0.0201] | 0.0174 | 0.317 [0.291-0.359] | 0.299 [0.237-0.370] |
| 1000 x 32 | `emeans-cpu` | core | 20 | k-means++ | 0.277 [0.276-0.278] | -0.50 [-0.98 to +0.06] | 1/10 | 0.0421 [0.0418-0.0425] | 0.0402 [0.0398-0.0442] | 0.0378 | 0.323 [0.270-0.462] | 0.346 [0.271-0.459] |
| 1000 x 32 | `emeans-gpu-native-fp32` | haystack | 5 | sample | 0.278 [0.277-0.279] | - | - | 1.88 [1.87-1.92] | 0.0391 [0.0355-0.0406] | 0.0381 | - | 0.290 [0.226-0.374] |
| 1000 x 32 | `emeans-gpu-native-fp32` | p20-sample | 20 | sample | 0.277 [0.276-0.278] | -0.62 [-0.91 to -0.05] | 0/10 | 1.9 [1.88-1.97] | 0.0504 [0.0473-0.052] | 0.0489 | 0.323 [0.253-0.386] | 0.369 [0.295-0.503] |
| 1000 x 32 | `emeans-gpu-native-fp32` | p5-kpp | 5 | k-means++ | 0.278 [0.277-0.28] | +0.20 [-0.43 to +0.37] | 7/10 | 1.89 [1.86-1.96] | 0.0438 [0.0405-0.0456] | 0.0386 | 0.307 [0.257-0.358] | 0.313 [0.235-0.383] |
| 1000 x 32 | `emeans-gpu-native-fp32` | core | 20 | k-means++ | 0.277 [0.276-0.278] | -0.42 [-0.81 to -0.07] | 0/10 | 1.91 [1.88-1.94] | 0.0534 [0.0511-0.0564] | 0.0495 | 0.307 [0.269-0.374] | 0.340 [0.260-0.460] |
| 1000 x 32 | `emeans-gpu-triton-fp32` | haystack | 5 | sample | 0.278 [0.277-0.279] | - | - | 0.982 [0.97-1.02] | 0.0367 [0.0334-0.0395] | 0.0445 | - | 0.290 [0.226-0.374] |
| 1000 x 32 | `emeans-gpu-triton-fp32` | p20-sample | 20 | sample | 0.276 [0.276-0.278] | -0.63 [-0.91 to -0.05] | 0/10 | 0.981 [0.971-1.03] | 0.0363 [0.0354-0.0434] | 0.0461 | 0.323 [0.253-0.386] | 0.371 [0.295-0.503] |
| 1000 x 32 | `emeans-gpu-triton-fp32` | p5-kpp | 5 | k-means++ | 0.278 [0.277-0.28] | +0.20 [-0.43 to +0.37] | 7/10 | 0.988 [0.972-1.01] | 0.0381 [0.0366-0.0395] | 0.0416 | 0.307 [0.257-0.358] | 0.313 [0.235-0.383] |
| 1000 x 32 | `emeans-gpu-triton-fp32` | core | 20 | k-means++ | 0.277 [0.276-0.278] | -0.42 [-0.81 to -0.07] | 0/10 | 0.988 [0.977-1] | 0.0403 [0.039-0.0437] | 0.0431 | 0.307 [0.269-0.374] | 0.340 [0.260-0.460] |
| 1000 x 32 | `emeans-gpu-triton-bf16` | haystack | 5 | sample | 0.278 [0.277-0.279] | - | - | 0.99 [0.972-1.04] | 0.0387 [0.0342-0.0403] | 0.0487 | - | 0.303 [0.261-0.378] |
| 1000 x 32 | `emeans-gpu-triton-bf16` | p20-sample | 20 | sample | 0.277 [0.276-0.277] | -0.58 [-0.92 to +0.05] | 1/10 | 0.989 [0.976-1.02] | 0.0407 [0.0354-0.0446] | 0.0497 | 0.319 [0.288-0.362] | 0.356 [0.264-0.444] |
| 1000 x 32 | `emeans-gpu-triton-bf16` | p5-kpp | 5 | k-means++ | 0.278 [0.277-0.279] | +0.11 [-0.44 to +0.37] | 7/10 | 0.983 [0.967-1.05] | 0.0381 [0.0366-0.0462] | 0.0425 | 0.294 [0.255-0.394] | 0.305 [0.235-0.397] |
| 1000 x 32 | `emeans-gpu-triton-bf16` | core | 20 | k-means++ | 0.277 [0.276-0.278] | -0.50 [-0.75 to -0.11] | 0/10 | 0.996 [0.979-1.01] | 0.0422 [0.0397-0.0462] | 0.0496 | 0.346 [0.287-0.407] | 0.353 [0.273-0.462] |
| 10000 x 100 | `emeans-cpu` | haystack | 5 | sample | 0.268 [0.267-0.268] | - | - | 0.154 [0.146-0.169] | 0.147 [0.145-0.162] | 0.152 | - | 0.419 [0.382-0.454] |
| 10000 x 100 | `emeans-cpu` | p20-sample | 20 | sample | 0.266 [0.266-0.267] | -0.42 [-0.66 to -0.20] | 0/10 | 0.316 [0.305-0.34] | 0.319 [0.303-0.374] | 0.315 | 0.450 [0.422-0.487] | 0.515 [0.451-0.561] |
| 10000 x 100 | `emeans-cpu` | p5-kpp | 5 | k-means++ | 0.267 [0.267-0.268] | -0.06 [-0.30 to +0.22] | 2/10 | 0.243 [0.237-0.251] | 0.241 [0.235-0.284] | 0.148 | 0.437 [0.406-0.469] | 0.433 [0.396-0.476] |
| 10000 x 100 | `emeans-cpu` | core | 20 | k-means++ | 0.266 [0.266-0.267] | -0.46 [-0.66 to -0.16] | 0/10 | 0.412 [0.404-0.42] | 0.415 [0.401-0.435] | 0.318 | 0.474 [0.423-0.496] | 0.522 [0.465-0.571] |
| 10000 x 100 | `emeans-gpu-native-fp32` | haystack | 5 | sample | 0.268 [0.267-0.268] | - | - | 1.91 [1.88-1.96] | 0.0578 [0.0555-0.059] | 0.0528 | - | 0.430 [0.384-0.482] |
| 10000 x 100 | `emeans-gpu-native-fp32` | p20-sample | 20 | sample | 0.266 [0.266-0.267] | -0.38 [-0.58 to -0.18] | 0/10 | 2 [1.98-2.05] | 0.158 [0.156-0.159] | 0.154 | 0.454 [0.423-0.483] | 0.515 [0.466-0.553] |
| 10000 x 100 | `emeans-gpu-native-fp32` | p5-kpp | 5 | k-means++ | 0.267 [0.267-0.267] | -0.13 [-0.20 to +0.18] | 2/10 | 2.01 [1.97-2.07] | 0.158 [0.151-0.169] | 0.0624 | 0.435 [0.412-0.480] | 0.440 [0.405-0.494] |
| 10000 x 100 | `emeans-gpu-native-fp32` | core | 20 | k-means++ | 0.267 [0.266-0.267] | -0.38 [-0.60 to -0.14] | 0/10 | 2.1 [2.08-2.12] | 0.255 [0.254-0.261] | 0.158 | 0.452 [0.412-0.500] | 0.502 [0.467-0.555] |
| 10000 x 100 | `emeans-gpu-triton-fp32` | haystack | 5 | sample | 0.268 [0.267-0.268] | - | - | 0.979 [0.964-1.22] | 0.0291 [0.0256-0.034] | 0.0405 | - | 0.431 [0.388-0.483] |
| 10000 x 100 | `emeans-gpu-triton-fp32` | p20-sample | 20 | sample | 0.267 [0.266-0.267] | -0.35 [-0.49 to -0.21] | 0/10 | 0.999 [0.982-1.02] | 0.0512 [0.0449-0.0519] | 0.06 | 0.453 [0.423-0.482] | 0.500 [0.455-0.557] |
| 10000 x 100 | `emeans-gpu-triton-fp32` | p5-kpp | 5 | k-means++ | 0.267 [0.267-0.268] | -0.12 [-0.20 to +0.20] | 2/10 | 1.08 [1.07-1.1] | 0.138 [0.13-0.141] | 0.0413 | 0.440 [0.411-0.477] | 0.439 [0.403-0.494] |
| 10000 x 100 | `emeans-gpu-triton-fp32` | core | 20 | k-means++ | 0.266 [0.266-0.267] | -0.43 [-0.60 to -0.22] | 0/10 | 1.1 [1.07-1.11] | 0.153 [0.151-0.167] | 0.0622 | 0.461 [0.412-0.500] | 0.518 [0.483-0.564] |
| 10000 x 100 | `emeans-gpu-triton-bf16` | haystack | 5 | sample | 0.267 [0.267-0.268] | - | - | 0.969 [0.96-1.18] | 0.0294 [0.0258-0.0305] | 0.0346 | - | 0.426 [0.391-0.466] |
| 10000 x 100 | `emeans-gpu-triton-bf16` | p20-sample | 20 | sample | 0.266 [0.266-0.267] | -0.31 [-0.47 to -0.24] | 0/10 | 1 [0.984-1.02] | 0.0505 [0.0442-0.0518] | 0.06 | 0.463 [0.446-0.491] | 0.498 [0.465-0.558] |
| 10000 x 100 | `emeans-gpu-triton-bf16` | p5-kpp | 5 | k-means++ | 0.267 [0.267-0.268] | -0.04 [-0.26 to +0.30] | 4/10 | 1.07 [1.06-1.11] | 0.131 [0.128-0.138] | 0.0351 | 0.435 [0.405-0.481] | 0.434 [0.403-0.486] |
| 10000 x 100 | `emeans-gpu-triton-bf16` | core | 20 | k-means++ | 0.266 [0.266-0.267] | -0.37 [-0.62 to -0.15] | 0/10 | 1.09 [1.08-1.11] | 0.151 [0.148-0.153] | 0.0607 | 0.464 [0.423-0.500] | 0.517 [0.464-0.564] |
| 10000 x 1000 | `emeans-cpu` | haystack | 5 | sample | 0.216 [0.215-0.217] | - | - | 0.489 [0.475-0.526] | 0.484 [0.462-0.529] | 0.487 | - | 0.162 [0.152-0.174] |
| 10000 x 1000 | `emeans-cpu` | p20-sample | 20 | sample | 0.214 [0.213-0.214] | -1.15 [-1.67 to -0.86] | 0/10 | 1.57 [1.53-1.63] | 1.65 [1.52-1.69] | 1.56 | 0.190 [0.176-0.198] | 0.222 [0.205-0.239] |
| 10000 x 1000 | `emeans-cpu` | p5-kpp | 5 | k-means++ | 0.216 [0.216-0.217] | -0.00 [-0.11 to +0.42] | 5/10 | 1.22 [1.2-1.26] | 1.32 [1.21-1.46] | 0.479 | 0.170 [0.165-0.180] | 0.165 [0.156-0.178] |
| 10000 x 1000 | `emeans-cpu` | core | 20 | k-means++ | 0.213 [0.213-0.214] | -1.31 [-1.72 to -0.92] | 0/10 | 2.41 [2.26-2.63] | 2.51 [2.29-2.57] | 1.65 | 0.187 [0.178-0.193] | 0.231 [0.217-0.247] |
| 10000 x 1000 | `emeans-gpu-native-fp32` | haystack | 5 | sample | 0.216 [0.216-0.217] | - | - | 1.92 [1.9-1.96] | 0.0819 [0.081-0.0835] | 0.0781 | - | 0.161 [0.152-0.172] |
| 10000 x 1000 | `emeans-gpu-native-fp32` | p20-sample | 20 | sample | 0.214 [0.213-0.214] | -1.21 [-1.43 to -0.96] | 0/10 | 2.05 [2.03-2.09] | 0.206 [0.201-0.209] | 0.202 | 0.186 [0.177-0.201] | 0.222 [0.204-0.233] |
| 10000 x 1000 | `emeans-gpu-native-fp32` | p5-kpp | 5 | k-means++ | 0.216 [0.215-0.217] | +0.01 [-0.39 to +0.25] | 6/10 | 2.71 [2.67-2.78] | 0.839 [0.833-0.886] | 0.0792 | 0.170 [0.166-0.181] | 0.167 [0.157-0.176] |
| 10000 x 1000 | `emeans-gpu-native-fp32` | core | 20 | k-means++ | 0.213 [0.213-0.214] | -1.30 [-1.60 to -0.96] | 0/10 | 2.81 [2.78-2.9] | 0.967 [0.939-0.996] | 0.205 | 0.184 [0.175-0.197] | 0.230 [0.213-0.249] |
| 10000 x 1000 | `emeans-gpu-triton-fp32` | haystack | 5 | sample | 0.216 [0.216-0.217] | - | - | 1 [0.991-1.03] | 0.0584 [0.0576-0.0591] | 0.0638 | - | 0.161 [0.152-0.173] |
| 10000 x 1000 | `emeans-gpu-triton-fp32` | p20-sample | 20 | sample | 0.214 [0.213-0.214] | -1.25 [-1.45 to -0.94] | 0/10 | 1.04 [1.03-1.07] | 0.1 [0.1-0.102] | 0.107 | 0.186 [0.180-0.201] | 0.223 [0.212-0.238] |
| 10000 x 1000 | `emeans-gpu-triton-fp32` | p5-kpp | 5 | k-means++ | 0.216 [0.215-0.217] | -0.00 [-0.38 to +0.22] | 5/10 | 1.77 [1.74-1.83] | 0.831 [0.806-0.912] | 0.0656 | 0.170 [0.166-0.181] | 0.166 [0.157-0.175] |
| 10000 x 1000 | `emeans-gpu-triton-fp32` | core | 20 | k-means++ | 0.213 [0.213-0.214] | -1.35 [-1.61 to -1.05] | 0/10 | 1.83 [1.77-1.87] | 0.864 [0.853-0.944] | 0.108 | 0.185 [0.180-0.199] | 0.234 [0.218-0.245] |
| 10000 x 1000 | `emeans-gpu-triton-bf16` | haystack | 5 | sample | 0.216 [0.216-0.217] | - | - | 0.976 [0.956-0.994] | 0.0304 [0.0291-0.0312] | 0.0356 | - | 0.161 [0.151-0.175] |
| 10000 x 1000 | `emeans-gpu-triton-bf16` | p20-sample | 20 | sample | 0.213 [0.213-0.214] | -1.36 [-1.57 to -1.12] | 0/10 | 0.984 [0.976-1.02] | 0.045 [0.0444-0.0456] | 0.0511 | 0.190 [0.181-0.200] | 0.223 [0.205-0.235] |
| 10000 x 1000 | `emeans-gpu-triton-bf16` | p5-kpp | 5 | k-means++ | 0.216 [0.216-0.217] | -0.13 [-0.44 to +0.20] | 2/10 | 1.75 [1.71-2.24] | 0.804 [0.773-0.955] | 0.0363 | 0.176 [0.167-0.179] | 0.169 [0.160-0.178] |
| 10000 x 1000 | `emeans-gpu-triton-bf16` | core | 20 | k-means++ | 0.213 [0.213-0.214] | -1.36 [-1.59 to -1.11] | 0/10 | 1.76 [1.73-1.81] | 0.866 [0.798-0.941] | 0.0524 | 0.180 [0.176-0.196] | 0.225 [0.208-0.242] |
| 100000 x 100 | `emeans-cpu` | haystack | 5 | sample | 0.269 [0.269-0.27] | - | - | 0.684 [0.673-0.756] | 0.685 [0.678-0.716] | 0.678 | - | 0.556 [0.511-0.614] |
| 100000 x 100 | `emeans-cpu` | p20-sample | 20 | sample | 0.269 [0.269-0.269] | -0.09 [-0.12 to +0.01] | 1/10 | 2.95 [2.92-3.01] | 2.97 [2.9-3.03] | 2.94 | 0.640 [0.597-0.685] | 0.601 [0.527-0.667] |
| 100000 x 100 | `emeans-cpu` | p5-kpp | 5 | k-means++ | 0.269 [0.269-0.27] | -0.02 [-0.12 to +0.13] | 2/10 | 2.04 [1.98-2.08] | 2.04 [2.01-2.08] | 0.682 | 0.546 [0.484-0.621] | 0.546 [0.496-0.589] |
| 100000 x 100 | `emeans-cpu` | core | 20 | k-means++ | 0.269 [0.269-0.269] | -0.10 [-0.19 to +0.02] | 1/10 | 4.34 [4.23-4.42] | 4.34 [4.24-4.4] | 2.98 | 0.579 [0.531-0.620] | 0.609 [0.532-0.708] |
| 100000 x 100 | `emeans-gpu-native-fp32` | haystack | 5 | sample | 0.269 [0.269-0.27] | - | - | 2.34 [2.32-2.46] | 0.363 [0.361-0.365] | 0.47 | - | 0.555 [0.489-0.596] |
| 100000 x 100 | `emeans-gpu-native-fp32` | p20-sample | 20 | sample | 0.269 [0.269-0.269] | -0.07 [-0.16 to -0.01] | 0/10 | 3.32 [3.3-3.35] | 1.35 [1.34-1.35] | 1.45 | 0.634 [0.592-0.687] | 0.618 [0.559-0.695] |
| 100000 x 100 | `emeans-gpu-native-fp32` | p5-kpp | 5 | k-means++ | 0.269 [0.269-0.27] | -0.01 [-0.13 to +0.07] | 4/10 | 3.68 [3.65-3.74] | 1.71 [1.7-1.75] | 0.467 | 0.564 [0.533-0.602] | 0.566 [0.507-0.628] |
| 100000 x 100 | `emeans-gpu-native-fp32` | core | 20 | k-means++ | 0.269 [0.269-0.269] | -0.04 [-0.13 to +0.02] | 3/10 | 4.66 [4.64-4.71] | 2.7 [2.68-2.74] | 1.46 | 0.575 [0.548-0.646] | 0.585 [0.513-0.650] |
| 100000 x 100 | `emeans-gpu-triton-fp32` | haystack | 5 | sample | 0.269 [0.269-0.269] | - | - | 1.23 [1.22-1.25] | 0.0665 [0.066-0.0667] | 0.274 | - | 0.559 [0.494-0.592] |
| 100000 x 100 | `emeans-gpu-triton-fp32` | p20-sample | 20 | sample | 0.269 [0.269-0.269] | -0.06 [-0.17 to -0.02] | 0/10 | 1.36 [1.35-1.37] | 0.198 [0.198-0.199] | 0.397 | 0.643 [0.581-0.699] | 0.609 [0.542-0.657] |
| 100000 x 100 | `emeans-gpu-triton-fp32` | p5-kpp | 5 | k-means++ | 0.269 [0.269-0.27] | +0.04 [-0.10 to +0.08] | 6/10 | 2.58 [2.56-2.61] | 1.4 [1.39-1.43] | 0.27 | 0.575 [0.521-0.607] | 0.563 [0.516-0.641] |
| 100000 x 100 | `emeans-gpu-triton-fp32` | core | 20 | k-means++ | 0.269 [0.269-0.269] | -0.06 [-0.14 to +0.03] | 3/10 | 2.69 [2.67-2.71] | 1.53 [1.52-1.54] | 0.396 | 0.585 [0.546-0.623] | 0.592 [0.529-0.669] |
| 100000 x 100 | `emeans-gpu-triton-bf16` | haystack | 5 | sample | 0.269 [0.269-0.27] | - | - | 1.23 [1.22-1.25] | 0.0607 [0.0604-0.062] | 0.264 | - | 0.541 [0.490-0.600] |
| 100000 x 100 | `emeans-gpu-triton-bf16` | p20-sample | 20 | sample | 0.269 [0.269-0.269] | -0.07 [-0.17 to +0.00] | 1/10 | 1.31 [1.3-1.33] | 0.158 [0.158-0.159] | 0.356 | 0.626 [0.572-0.679] | 0.587 [0.545-0.673] |
| 100000 x 100 | `emeans-gpu-triton-bf16` | p5-kpp | 5 | k-means++ | 0.269 [0.269-0.27] | -0.02 [-0.09 to +0.09] | 5/10 | 2.56 [2.54-2.64] | 1.41 [1.39-1.44] | 0.265 | 0.549 [0.482-0.608] | 0.552 [0.484-0.616] |
| 100000 x 100 | `emeans-gpu-triton-bf16` | core | 20 | k-means++ | 0.269 [0.269-0.269] | -0.06 [-0.16 to -0.01] | 0/10 | 2.65 [2.62-2.69] | 1.48 [1.48-1.52] | 0.358 | 0.574 [0.550-0.614] | 0.593 [0.497-0.679] |

#### random

Random data has no clusters: read it for speed, not for quality.

| n x k | method | setting | passes | seeding | objective | change vs haystack (%) | worse seeds | cold s | warm s | training s without seeding | ARI vs haystack | ARI between seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1000 x 32 | `emeans-cpu` | haystack | 5 | sample | 731 [729-733] | - | - | 0.0156 [0.015-0.0272] | 0.014 [0.0135-0.0182] | 0.0145 | - | 0.008 [-0.002-0.020] |
| 1000 x 32 | `emeans-cpu` | p20-sample | 20 | sample | 730 [729-731] | -0.17 [-0.50 to +0.09] | 2/10 | 0.0363 [0.036-0.0367] | 0.0341 [0.0337-0.0349] | 0.0352 | 0.007 [0.004-0.011] | 0.009 [0.002-0.014] |
| 1000 x 32 | `emeans-cpu` | p5-kpp | 5 | k-means++ | 732 [730-733] | -0.03 [-0.34 to +0.44] | 4/10 | 0.0187 [0.0177-0.0248] | 0.0165 [0.0161-0.0215] | 0.0143 | 0.012 [0.005-0.018] | 0.006 [-0.002-0.018] |
| 1000 x 32 | `emeans-cpu` | core | 20 | k-means++ | 730 [729-731] | -0.16 [-0.48 to +0.08] | 1/10 | 0.0397 [0.0392-0.043] | 0.0368 [0.0365-0.0376] | 0.035 | 0.008 [0.005-0.013] | 0.011 [0.001-0.017] |
| 1000 x 32 | `emeans-gpu-native-fp32` | haystack | 5 | sample | 732 [730-734] | - | - | 1.89 [1.86-1.92] | 0.0381 [0.0367-0.0401] | 0.0376 | - | 0.007 [-0.005-0.019] |
| 1000 x 32 | `emeans-gpu-native-fp32` | p20-sample | 20 | sample | 730 [728-731] | -0.32 [-0.59 to +0.04] | 1/10 | 1.88 [1.86-1.94] | 0.0491 [0.0463-0.0531] | 0.048 | 0.006 [0.002-0.013] | 0.008 [-0.000-0.021] |
| 1000 x 32 | `emeans-gpu-native-fp32` | p5-kpp | 5 | k-means++ | 731 [730-732] | -0.05 [-0.34 to +0.09] | 4/10 | 1.88 [1.86-1.92] | 0.0414 [0.0391-0.0465] | 0.0375 | 0.013 [0.007-0.020] | 0.008 [-0.004-0.018] |
| 1000 x 32 | `emeans-gpu-native-fp32` | core | 20 | k-means++ | 730 [729-731] | -0.18 [-0.51 to +0.02] | 1/10 | 1.9 [1.87-1.94] | 0.0536 [0.0497-0.0562] | 0.0486 | 0.009 [0.002-0.015] | 0.009 [-0.000-0.016] |
| 1000 x 32 | `emeans-gpu-triton-fp32` | haystack | 5 | sample | 732 [730-734] | - | - | 0.988 [0.973-2] | 0.0305 [0.0288-0.032] | 0.0401 | - | 0.007 [-0.005-0.019] |
| 1000 x 32 | `emeans-gpu-triton-fp32` | p20-sample | 20 | sample | 730 [728-731] | -0.32 [-0.59 to +0.04] | 1/10 | 0.984 [0.975-1] | 0.0309 [0.0304-0.0324] | 0.0441 | 0.006 [0.002-0.013] | 0.008 [-0.000-0.021] |
| 1000 x 32 | `emeans-gpu-triton-fp32` | p5-kpp | 5 | k-means++ | 731 [730-732] | -0.07 [-0.34 to +0.09] | 3/10 | 0.982 [0.963-1.01] | 0.0335 [0.0327-0.037] | 0.0371 | 0.012 [0.006-0.020] | 0.008 [-0.004-0.020] |
| 1000 x 32 | `emeans-gpu-triton-fp32` | core | 20 | k-means++ | 730 [729-731] | -0.18 [-0.51 to +0.02] | 1/10 | 0.989 [0.969-1.01] | 0.0346 [0.0337-0.0366] | 0.0383 | 0.009 [0.002-0.015] | 0.009 [-0.000-0.016] |
| 1000 x 32 | `emeans-gpu-triton-bf16` | haystack | 5 | sample | 732 [730-732] | - | - | 0.986 [0.969-1.01] | 0.0335 [0.0297-0.0349] | 0.0419 | - | 0.008 [0.001-0.020] |
| 1000 x 32 | `emeans-gpu-triton-bf16` | p20-sample | 20 | sample | 730 [729-732] | -0.22 [-0.41 to -0.04] | 0/10 | 0.978 [0.966-0.991] | 0.0319 [0.031-0.0364] | 0.04 | 0.013 [0.003-0.022] | 0.010 [-0.004-0.024] |
| 1000 x 32 | `emeans-gpu-triton-bf16` | p5-kpp | 5 | k-means++ | 731 [730-734] | -0.05 [-0.34 to +0.37] | 4/10 | 0.987 [0.973-1] | 0.0334 [0.0321-0.0392] | 0.0374 | 0.009 [0.005-0.015] | 0.007 [-0.001-0.017] |
| 1000 x 32 | `emeans-gpu-triton-bf16` | core | 20 | k-means++ | 730 [729-731] | -0.24 [-0.46 to -0.07] | 0/10 | 0.988 [0.973-1] | 0.0355 [0.0336-0.0398] | 0.0392 | 0.008 [0.004-0.019] | 0.009 [0.004-0.018] |
| 10000 x 100 | `emeans-cpu` | haystack | 5 | sample | 748 [747-748] | - | - | 0.155 [0.148-0.169] | 0.148 [0.142-0.178] | 0.153 | - | 0.003 [0.002-0.003] |
| 10000 x 100 | `emeans-cpu` | p20-sample | 20 | sample | 747 [747-747] | -0.09 [-0.22 to -0.00] | 0/10 | 0.341 [0.321-0.368] | 0.332 [0.312-0.388] | 0.339 | 0.003 [0.002-0.003] | 0.003 [0.003-0.004] |
| 10000 x 100 | `emeans-cpu` | p5-kpp | 5 | k-means++ | 748 [747-748] | -0.02 [-0.15 to +0.11] | 4/10 | 0.249 [0.238-0.257] | 0.245 [0.239-0.272] | 0.152 | 0.003 [0.002-0.003] | 0.003 [0.002-0.003] |
| 10000 x 100 | `emeans-cpu` | core | 20 | k-means++ | 747 [747-747] | -0.09 [-0.19 to +0.01] | 1/10 | 0.427 [0.417-0.437] | 0.431 [0.423-0.44] | 0.332 | 0.003 [0.002-0.003] | 0.003 [0.003-0.004] |
| 10000 x 100 | `emeans-gpu-native-fp32` | haystack | 5 | sample | 748 [747-748] | - | - | 1.9 [1.88-1.94] | 0.0584 [0.0553-0.059] | 0.0537 | - | 0.003 [0.002-0.003] |
| 10000 x 100 | `emeans-gpu-native-fp32` | p20-sample | 20 | sample | 747 [747-747] | -0.07 [-0.14 to +0.03] | 1/10 | 2 [1.98-2.07] | 0.163 [0.161-0.167] | 0.16 | 0.003 [0.002-0.003] | 0.003 [0.002-0.004] |
| 10000 x 100 | `emeans-gpu-native-fp32` | p5-kpp | 5 | k-means++ | 748 [747-748] | +0.01 [-0.11 to +0.15] | 5/10 | 2.01 [1.99-2.03] | 0.156 [0.152-0.164] | 0.063 | 0.003 [0.002-0.003] | 0.003 [0.002-0.003] |
| 10000 x 100 | `emeans-gpu-native-fp32` | core | 20 | k-means++ | 747 [747-747] | -0.10 [-0.16 to -0.01] | 0/10 | 2.13 [2.08-2.17] | 0.261 [0.258-0.263] | 0.166 | 0.003 [0.003-0.003] | 0.003 [0.003-0.004] |
| 10000 x 100 | `emeans-gpu-triton-fp32` | haystack | 5 | sample | 748 [747-748] | - | - | 0.982 [0.964-1.4] | 0.0256 [0.0231-0.0265] | 0.0396 | - | 0.003 [0.002-0.003] |
| 10000 x 100 | `emeans-gpu-triton-fp32` | p20-sample | 20 | sample | 747 [747-747] | -0.07 [-0.13 to +0.03] | 1/10 | 0.999 [0.988-1.08] | 0.0458 [0.0423-0.0491] | 0.0579 | 0.003 [0.002-0.003] | 0.003 [0.003-0.004] |
| 10000 x 100 | `emeans-gpu-triton-fp32` | p5-kpp | 5 | k-means++ | 748 [747-748] | +0.01 [-0.11 to +0.15] | 5/10 | 1.08 [1.07-1.09] | 0.137 [0.121-0.146] | 0.0412 | 0.003 [0.002-0.003] | 0.003 [0.002-0.003] |
| 10000 x 100 | `emeans-gpu-triton-fp32` | core | 20 | k-means++ | 747 [747-747] | -0.09 [-0.17 to -0.01] | 0/10 | 1.1 [1.08-1.11] | 0.149 [0.141-0.157] | 0.061 | 0.003 [0.003-0.003] | 0.003 [0.003-0.004] |
| 10000 x 100 | `emeans-gpu-triton-bf16` | haystack | 5 | sample | 748 [747-748] | - | - | 0.972 [0.957-1.2] | 0.0273 [0.0233-0.0291] | 0.033 | - | 0.003 [0.002-0.003] |
| 10000 x 100 | `emeans-gpu-triton-bf16` | p20-sample | 20 | sample | 747 [747-747] | -0.08 [-0.16 to -0.03] | 0/10 | 0.991 [0.976-1.01] | 0.0444 [0.0413-0.0452] | 0.0517 | 0.003 [0.003-0.003] | 0.003 [0.003-0.004] |
| 10000 x 100 | `emeans-gpu-triton-bf16` | p5-kpp | 5 | k-means++ | 748 [747-749] | +0.00 [-0.12 to +0.18] | 5/10 | 1.07 [1.05-1.09] | 0.127 [0.123-0.134] | 0.0311 | 0.003 [0.003-0.003] | 0.003 [0.002-0.003] |
| 10000 x 100 | `emeans-gpu-triton-bf16` | core | 20 | k-means++ | 747 [747-747] | -0.08 [-0.16 to -0.03] | 0/10 | 1.1 [1.08-1.11] | 0.144 [0.135-0.153] | 0.0556 | 0.003 [0.002-0.003] | 0.003 [0.003-0.005] |
| 10000 x 1000 | `emeans-cpu` | haystack | 5 | sample | 670 [667-686] | - | - | 0.444 [0.434-0.453] | 0.443 [0.427-0.454] | 0.442 | - | 0.001 [0.001-0.002] |
| 10000 x 1000 | `emeans-cpu` | p20-sample | 20 | sample | 669 [668-669] | -0.13 [-2.45 to +0.20] | 3/10 | 1.53 [1.48-1.59] | 1.59 [1.47-1.61] | 1.53 | 0.001 [0.001-0.002] | 0.001 [0.001-0.002] |
| 10000 x 1000 | `emeans-cpu` | p5-kpp | 5 | k-means++ | 673 [667-686] | +0.31 [-2.03 to +2.61] | 5/10 | 1.22 [1.21-1.3] | 1.3 [1.2-1.36] | 0.463 | 0.001 [0.001-0.002] | 0.001 [0.001-0.001] |
| 10000 x 1000 | `emeans-cpu` | core | 20 | k-means++ | 669 [668-670] | -0.10 [-2.53 to +0.27] | 3/10 | 2.39 [2.24-2.43] | 2.42 [2.24-2.53] | 1.6 | 0.001 [0.001-0.001] | 0.001 [0.001-0.002] |
| 10000 x 1000 | `emeans-gpu-native-fp32` | haystack | 5 | sample | 669 [667-673] | - | - | 1.92 [1.9-1.98] | 0.0812 [0.0797-0.083] | 0.0773 | - | 0.001 [0.001-0.001] |
| 10000 x 1000 | `emeans-gpu-native-fp32` | p20-sample | 20 | sample | 669 [668-669] | -0.14 [-0.67 to +0.20] | 3/10 | 2.05 [2.04-2.08] | 0.211 [0.205-0.213] | 0.207 | 0.001 [0.001-0.002] | 0.001 [0.001-0.002] |
| 10000 x 1000 | `emeans-gpu-native-fp32` | p5-kpp | 5 | k-means++ | 673 [668-687] | +0.45 [-0.13 to +2.31] | 8/10 | 2.68 [2.63-2.74] | 0.839 [0.829-0.868] | 0.0783 | 0.001 [0.001-0.002] | 0.001 [0.001-0.001] |
| 10000 x 1000 | `emeans-gpu-native-fp32` | core | 20 | k-means++ | 668 [668-669] | -0.14 [-0.56 to +0.19] | 2/10 | 2.8 [2.78-2.86] | 0.966 [0.943-1.01] | 0.208 | 0.001 [0.001-0.002] | 0.001 [0.001-0.002] |
| 10000 x 1000 | `emeans-gpu-triton-fp32` | haystack | 5 | sample | 670 [667-673] | - | - | 1.01 [0.987-1.05] | 0.0565 [0.0561-0.0576] | 0.0633 | - | 0.001 [0.001-0.002] |
| 10000 x 1000 | `emeans-gpu-triton-fp32` | p20-sample | 20 | sample | 669 [668-669] | -0.18 [-0.67 to +0.24] | 2/10 | 1.05 [1.03-1.07] | 0.0985 [0.0982-0.0996] | 0.105 | 0.001 [0.001-0.001] | 0.001 [0.001-0.002] |
| 10000 x 1000 | `emeans-gpu-triton-fp32` | p5-kpp | 5 | k-means++ | 673 [668-687] | +0.41 [-0.16 to +2.43] | 8/10 | 1.76 [1.72-1.81] | 0.878 [0.812-0.942] | 0.0651 | 0.001 [0.001-0.001] | 0.001 [0.001-0.001] |
| 10000 x 1000 | `emeans-gpu-triton-fp32` | core | 20 | k-means++ | 669 [668-669] | -0.16 [-0.58 to +0.32] | 2/10 | 1.8 [1.76-1.87] | 0.86 [0.851-0.902] | 0.106 | 0.001 [0.001-0.002] | 0.001 [0.001-0.002] |
| 10000 x 1000 | `emeans-gpu-triton-bf16` | haystack | 5 | sample | 670 [667-673] | - | - | 0.979 [0.96-0.992] | 0.0274 [0.0271-0.0283] | 0.0312 | - | 0.001 [0.001-0.002] |
| 10000 x 1000 | `emeans-gpu-triton-bf16` | p20-sample | 20 | sample | 668 [668-669] | -0.19 [-0.61 to +0.16] | 2/10 | 0.993 [0.97-1.01] | 0.0421 [0.0411-0.0431] | 0.0479 | 0.001 [0.001-0.002] | 0.001 [0.001-0.002] |
| 10000 x 1000 | `emeans-gpu-triton-bf16` | p5-kpp | 5 | k-means++ | 672 [668-686] | +0.40 [-0.18 to +2.16] | 9/10 | 1.74 [1.72-1.84] | 0.807 [0.776-0.867] | 0.0313 | 0.001 [0.001-0.002] | 0.001 [0.001-0.002] |
| 10000 x 1000 | `emeans-gpu-triton-bf16` | core | 20 | k-means++ | 668 [668-669] | -0.17 [-0.54 to +0.27] | 2/10 | 1.76 [1.73-1.83] | 0.862 [0.821-0.905] | 0.0493 | 0.001 [0.001-0.002] | 0.001 [0.001-0.002] |
| 100000 x 100 | `emeans-cpu` | haystack | 5 | sample | 759 [759-759] | - | - | 0.78 [0.747-0.845] | 0.782 [0.746-0.879] | 0.774 | - | 0.001 [0.001-0.001] |
| 100000 x 100 | `emeans-cpu` | p20-sample | 20 | sample | 758 [758-758] | -0.09 [-0.09 to -0.09] | 0/10 | 2.99 [2.9-3.12] | 2.99 [2.95-3.13] | 2.98 | 0.001 [0.001-0.001] | 0.002 [0.001-0.002] |
| 100000 x 100 | `emeans-cpu` | p5-kpp | 5 | k-means++ | 759 [759-759] | +0.00 [-0.00 to +0.01] | 7/10 | 2.15 [2.11-2.18] | 2.13 [2.1-2.16] | 0.783 | 0.001 [0.001-0.001] | 0.001 [0.001-0.001] |
| 100000 x 100 | `emeans-cpu` | core | 20 | k-means++ | 758 [758-758] | -0.09 [-0.09 to -0.09] | 0/10 | 4.33 [4.29-4.39] | 4.35 [4.29-4.42] | 2.97 | 0.001 [0.001-0.001] | 0.002 [0.001-0.002] |
| 100000 x 100 | `emeans-gpu-native-fp32` | haystack | 5 | sample | 759 [759-759] | - | - | 2.37 [2.32-2.41] | 0.374 [0.372-0.377] | 0.484 | - | 0.001 [0.001-0.001] |
| 100000 x 100 | `emeans-gpu-native-fp32` | p20-sample | 20 | sample | 758 [758-758] | -0.09 [-0.10 to -0.09] | 0/10 | 3.38 [3.35-3.41] | 1.41 [1.4-1.41] | 1.52 | 0.001 [0.001-0.001] | 0.002 [0.001-0.002] |
| 100000 x 100 | `emeans-gpu-native-fp32` | p5-kpp | 5 | k-means++ | 759 [759-759] | -0.00 [-0.01 to +0.00] | 1/10 | 3.69 [3.67-3.73] | 1.72 [1.71-1.77] | 0.48 | 0.001 [0.001-0.001] | 0.001 [0.001-0.001] |
| 100000 x 100 | `emeans-gpu-native-fp32` | core | 20 | k-means++ | 758 [758-758] | -0.09 [-0.10 to -0.09] | 0/10 | 4.73 [4.7-4.76] | 2.76 [2.75-2.79] | 1.51 | 0.001 [0.001-0.001] | 0.002 [0.001-0.002] |
| 100000 x 100 | `emeans-gpu-triton-fp32` | haystack | 5 | sample | 759 [759-759] | - | - | 1.23 [1.22-1.24] | 0.0671 [0.0668-0.0676] | 0.271 | - | 0.001 [0.001-0.001] |
| 100000 x 100 | `emeans-gpu-triton-fp32` | p20-sample | 20 | sample | 758 [758-758] | -0.09 [-0.10 to -0.09] | 0/10 | 1.35 [1.33-1.37] | 0.193 [0.193-0.195] | 0.389 | 0.001 [0.001-0.001] | 0.002 [0.001-0.002] |
| 100000 x 100 | `emeans-gpu-triton-fp32` | p5-kpp | 5 | k-means++ | 759 [759-759] | -0.00 [-0.01 to +0.00] | 1/10 | 2.58 [2.55-2.61] | 1.4 [1.39-1.43] | 0.266 | 0.001 [0.001-0.001] | 0.001 [0.001-0.001] |
| 100000 x 100 | `emeans-gpu-triton-fp32` | core | 20 | k-means++ | 758 [758-758] | -0.09 [-0.10 to -0.09] | 0/10 | 2.7 [2.68-2.73] | 1.54 [1.52-1.58] | 0.389 | 0.001 [0.001-0.001] | 0.002 [0.001-0.002] |
| 100000 x 100 | `emeans-gpu-triton-bf16` | haystack | 5 | sample | 759 [759-759] | - | - | 1.22 [1.2-1.25] | 0.06 [0.0594-0.0606] | 0.258 | - | 0.001 [0.001-0.001] |
| 100000 x 100 | `emeans-gpu-triton-bf16` | p20-sample | 20 | sample | 758 [758-758] | -0.09 [-0.09 to -0.09] | 0/10 | 1.31 [1.3-1.33] | 0.152 [0.151-0.152] | 0.349 | 0.001 [0.001-0.001] | 0.002 [0.001-0.002] |
| 100000 x 100 | `emeans-gpu-triton-bf16` | p5-kpp | 5 | k-means++ | 759 [759-759] | +0.00 [-0.00 to +0.00] | 7/10 | 2.58 [2.55-2.61] | 1.41 [1.39-1.47] | 0.262 | 0.001 [0.001-0.001] | 0.001 [0.001-0.001] |
| 100000 x 100 | `emeans-gpu-triton-bf16` | core | 20 | k-means++ | 758 [758-758] | -0.09 [-0.09 to -0.09] | 0/10 | 2.63 [2.62-2.71] | 1.49 [1.49-1.6] | 0.349 | 0.001 [0.001-0.001] | 0.002 [0.001-0.002] |

### The three effects

Each effect is measured against `haystack` with the same method: the passes only (`p20-sample`), the seeding only (`p5-kpp`) and both (`core`, which at these sizes is 20 passes with k-means++ where n x k is at most 1e7). The objective is the median per-seed change in percent (negative is better). The time is the factor of the warm median fit time (`seconds`, without copy or labelling) against `haystack`.

| data | n x k | method | passes only: objective (%) | passes only: warm time | seeding only: objective (%) | seeding only: warm time | both: objective (%) | both: warm time |
|---|---|---|---|---|---|---|---|---|
| cohere | 1000 x 32 | `emeans-cpu` | -0.53 [-1.09 to +0.28] | x2.26 | -0.01 [-0.60 to +0.56] | x1.19 | -0.50 [-0.98 to +0.06] | x2.46 |
| cohere | 1000 x 32 | `emeans-gpu-native-fp32` | -0.62 [-0.91 to -0.05] | x1.30 | +0.20 [-0.43 to +0.37] | x1.12 | -0.42 [-0.81 to -0.07] | x1.38 |
| cohere | 1000 x 32 | `emeans-gpu-triton-fp32` | -0.63 [-0.91 to -0.05] | x0.99 | +0.20 [-0.43 to +0.37] | x1.04 | -0.42 [-0.81 to -0.07] | x1.10 |
| cohere | 1000 x 32 | `emeans-gpu-triton-bf16` | -0.58 [-0.92 to +0.05] | x1.06 | +0.11 [-0.44 to +0.37] | x0.99 | -0.50 [-0.75 to -0.11] | x1.10 |
| cohere | 10000 x 100 | `emeans-cpu` | -0.42 [-0.66 to -0.20] | x2.17 | -0.06 [-0.30 to +0.22] | x1.64 | -0.46 [-0.66 to -0.16] | x2.82 |
| cohere | 10000 x 100 | `emeans-gpu-native-fp32` | -0.38 [-0.58 to -0.18] | x2.84 | -0.13 [-0.20 to +0.18] | x2.79 | -0.38 [-0.60 to -0.14] | x4.58 |
| cohere | 10000 x 100 | `emeans-gpu-triton-fp32` | -0.35 [-0.49 to -0.21] | x1.90 | -0.12 [-0.20 to +0.20] | x5.24 | -0.43 [-0.60 to -0.22] | x5.86 |
| cohere | 10000 x 100 | `emeans-gpu-triton-bf16` | -0.31 [-0.47 to -0.24] | x1.84 | -0.04 [-0.26 to +0.30] | x4.91 | -0.37 [-0.62 to -0.15] | x5.67 |
| cohere | 10000 x 1000 | `emeans-cpu` | -1.15 [-1.67 to -0.86] | x3.41 | -0.00 [-0.11 to +0.42] | x2.73 | -1.31 [-1.72 to -0.92] | x5.19 |
| cohere | 10000 x 1000 | `emeans-gpu-native-fp32` | -1.21 [-1.43 to -0.96] | x2.58 | +0.01 [-0.39 to +0.25] | x10.63 | -1.30 [-1.60 to -0.96] | x12.26 |
| cohere | 10000 x 1000 | `emeans-gpu-triton-fp32` | -1.25 [-1.45 to -0.94] | x1.77 | -0.00 [-0.38 to +0.22] | x15.09 | -1.35 [-1.61 to -1.05] | x15.68 |
| cohere | 10000 x 1000 | `emeans-gpu-triton-bf16` | -1.36 [-1.57 to -1.12] | x1.56 | -0.13 [-0.44 to +0.20] | x30.13 | -1.36 [-1.59 to -1.11] | x32.46 |
| cohere | 100000 x 100 | `emeans-cpu` | -0.09 [-0.12 to +0.01] | x4.34 | -0.02 [-0.12 to +0.13] | x2.98 | -0.10 [-0.19 to +0.02] | x6.34 |
| cohere | 100000 x 100 | `emeans-gpu-native-fp32` | -0.07 [-0.16 to -0.01] | x3.83 | -0.01 [-0.13 to +0.07] | x4.86 | -0.04 [-0.13 to +0.02] | x7.69 |
| cohere | 100000 x 100 | `emeans-gpu-triton-fp32` | -0.06 [-0.17 to -0.02] | x3.59 | +0.04 [-0.10 to +0.08] | x27.11 | -0.06 [-0.14 to +0.03] | x29.71 |
| cohere | 100000 x 100 | `emeans-gpu-triton-bf16` | -0.07 [-0.17 to +0.00] | x3.16 | -0.02 [-0.09 to +0.09] | x30.78 | -0.06 [-0.16 to -0.01] | x32.38 |
| random | 1000 x 32 | `emeans-cpu` | -0.17 [-0.50 to +0.09] | x2.43 | -0.03 [-0.34 to +0.44] | x1.18 | -0.16 [-0.48 to +0.08] | x2.62 |
| random | 1000 x 32 | `emeans-gpu-native-fp32` | -0.32 [-0.59 to +0.04] | x1.30 | -0.05 [-0.34 to +0.09] | x1.08 | -0.18 [-0.51 to +0.02] | x1.42 |
| random | 1000 x 32 | `emeans-gpu-triton-fp32` | -0.32 [-0.59 to +0.04] | x1.02 | -0.07 [-0.34 to +0.09] | x1.11 | -0.18 [-0.51 to +0.02] | x1.15 |
| random | 1000 x 32 | `emeans-gpu-triton-bf16` | -0.22 [-0.41 to -0.04] | x0.94 | -0.05 [-0.34 to +0.37] | x0.98 | -0.24 [-0.46 to -0.07] | x1.05 |
| random | 10000 x 100 | `emeans-cpu` | -0.09 [-0.22 to -0.00] | x2.24 | -0.02 [-0.15 to +0.11] | x1.65 | -0.09 [-0.19 to +0.01] | x2.91 |
| random | 10000 x 100 | `emeans-gpu-native-fp32` | -0.07 [-0.14 to +0.03] | x2.92 | +0.01 [-0.11 to +0.15] | x2.73 | -0.10 [-0.16 to -0.01] | x4.64 |
| random | 10000 x 100 | `emeans-gpu-triton-fp32` | -0.07 [-0.13 to +0.03] | x1.95 | +0.01 [-0.11 to +0.15] | x6.08 | -0.09 [-0.17 to -0.01] | x6.62 |
| random | 10000 x 100 | `emeans-gpu-triton-bf16` | -0.08 [-0.16 to -0.03] | x1.74 | +0.00 [-0.12 to +0.18] | x5.16 | -0.08 [-0.16 to -0.03] | x5.86 |
| random | 10000 x 1000 | `emeans-cpu` | -0.13 [-2.45 to +0.20] | x3.60 | +0.31 [-2.03 to +2.61] | x2.95 | -0.10 [-2.53 to +0.27] | x5.47 |
| random | 10000 x 1000 | `emeans-gpu-native-fp32` | -0.14 [-0.67 to +0.20] | x2.67 | +0.45 [-0.13 to +2.31] | x10.73 | -0.14 [-0.56 to +0.19] | x12.37 |
| random | 10000 x 1000 | `emeans-gpu-triton-fp32` | -0.18 [-0.67 to +0.24] | x1.80 | +0.41 [-0.16 to +2.43] | x16.53 | -0.16 [-0.58 to +0.32] | x16.19 |
| random | 10000 x 1000 | `emeans-gpu-triton-bf16` | -0.19 [-0.61 to +0.16] | x1.62 | +0.40 [-0.18 to +2.16] | x33.92 | -0.17 [-0.54 to +0.27] | x36.24 |
| random | 100000 x 100 | `emeans-cpu` | -0.09 [-0.09 to -0.09] | x3.82 | +0.00 [-0.00 to +0.01] | x2.72 | -0.09 [-0.09 to -0.09] | x5.56 |
| random | 100000 x 100 | `emeans-gpu-native-fp32` | -0.09 [-0.10 to -0.09] | x3.88 | -0.00 [-0.01 to +0.00] | x4.75 | -0.09 [-0.10 to -0.09] | x7.63 |
| random | 100000 x 100 | `emeans-gpu-triton-fp32` | -0.09 [-0.10 to -0.09] | x3.44 | -0.00 [-0.01 to +0.00] | x26.76 | -0.09 [-0.10 to -0.09] | x29.34 |
| random | 100000 x 100 | `emeans-gpu-triton-bf16` | -0.09 [-0.09 to -0.09] | x3.06 | +0.00 [-0.00 to +0.00] | x31.13 | -0.09 [-0.09 to -0.09] | x33.08 |

### Where the GPU starts to pay

Rows are sorted by n x k. CPU and GPU are the same setting of the same data and size; the small sizes are shown with the `haystack`, the `p20-sample` and the `core` setting, the existing sizes with the grid's own defaults. GPU times include the host-to-device copy. The labelling columns are the time of assigning every row to its centroid after the fit, which is what the clusterer's own `gpu_threshold` is about.

| n x k value | data | n x k | setting | GPU engine | CPU cold s | GPU cold s (end to end) | cold CPU/GPU | CPU warm s | GPU warm s (end to end) | warm CPU/GPU | labelling CPU s | labelling GPU s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3.2e4 | cohere | 1000 x 32 | core | `emeans-gpu-native-fp32` | 0.0421 [0.0418-0.0425] | 1.91 [1.88-1.94] | x0.02 | 0.0402 [0.0398-0.0442] | 0.0534 [0.0511-0.0564] | x0.75 | 0.000948 | 0.000557 |
| 3.2e4 | cohere | 1000 x 32 | core | `emeans-gpu-triton-fp32` | 0.0421 [0.0418-0.0425] | 0.988 [0.977-1] | x0.04 | 0.0402 [0.0398-0.0442] | 0.0403 [0.039-0.0437] | x1.00 | 0.000948 | 0.000474 |
| 3.2e4 | cohere | 1000 x 32 | core | `emeans-gpu-triton-bf16` | 0.0421 [0.0418-0.0425] | 0.996 [0.979-1.01] | x0.04 | 0.0402 [0.0398-0.0442] | 0.0422 [0.0397-0.0462] | x0.95 | 0.000948 | 0.000537 |
| 3.2e4 | cohere | 1000 x 32 | haystack | `emeans-gpu-native-fp32` | 0.0185 [0.0174-0.025] | 1.88 [1.87-1.92] | x0.01 | 0.0164 [0.0159-0.0216] | 0.0391 [0.0355-0.0406] | x0.42 | 0.00095 | 0.000563 |
| 3.2e4 | cohere | 1000 x 32 | haystack | `emeans-gpu-triton-fp32` | 0.0185 [0.0174-0.025] | 0.982 [0.97-1.02] | x0.02 | 0.0164 [0.0159-0.0216] | 0.0367 [0.0334-0.0395] | x0.45 | 0.00095 | 0.000483 |
| 3.2e4 | cohere | 1000 x 32 | haystack | `emeans-gpu-triton-bf16` | 0.0185 [0.0174-0.025] | 0.99 [0.972-1.04] | x0.02 | 0.0164 [0.0159-0.0216] | 0.0387 [0.0342-0.0403] | x0.42 | 0.00095 | 0.00052 |
| 3.2e4 | cohere | 1000 x 32 | p20-sample | `emeans-gpu-native-fp32` | 0.0392 [0.0384-0.0419] | 1.9 [1.88-1.97] | x0.02 | 0.037 [0.0358-0.0374] | 0.0504 [0.0473-0.052] | x0.73 | 0.000947 | 0.000591 |
| 3.2e4 | cohere | 1000 x 32 | p20-sample | `emeans-gpu-triton-fp32` | 0.0392 [0.0384-0.0419] | 0.981 [0.971-1.03] | x0.04 | 0.037 [0.0358-0.0374] | 0.0363 [0.0354-0.0434] | x1.02 | 0.000947 | 0.000468 |
| 3.2e4 | cohere | 1000 x 32 | p20-sample | `emeans-gpu-triton-bf16` | 0.0392 [0.0384-0.0419] | 0.989 [0.976-1.02] | x0.04 | 0.037 [0.0358-0.0374] | 0.0407 [0.0354-0.0446] | x0.91 | 0.000947 | 0.000525 |
| 3.2e4 | random | 1000 x 32 | core | `emeans-gpu-native-fp32` | 0.0397 [0.0392-0.043] | 1.9 [1.87-1.94] | x0.02 | 0.0368 [0.0365-0.0376] | 0.0536 [0.0497-0.0562] | x0.69 | 0.001 | 0.000596 |
| 3.2e4 | random | 1000 x 32 | core | `emeans-gpu-triton-fp32` | 0.0397 [0.0392-0.043] | 0.989 [0.969-1.01] | x0.04 | 0.0368 [0.0365-0.0376] | 0.0346 [0.0337-0.0366] | x1.06 | 0.001 | 0.000472 |
| 3.2e4 | random | 1000 x 32 | core | `emeans-gpu-triton-bf16` | 0.0397 [0.0392-0.043] | 0.988 [0.973-1] | x0.04 | 0.0368 [0.0365-0.0376] | 0.0355 [0.0336-0.0398] | x1.04 | 0.001 | 0.000533 |
| 3.2e4 | random | 1000 x 32 | haystack | `emeans-gpu-native-fp32` | 0.0156 [0.015-0.0272] | 1.89 [1.86-1.92] | x0.01 | 0.014 [0.0135-0.0182] | 0.0381 [0.0367-0.0401] | x0.37 | 0.00101 | 0.000602 |
| 3.2e4 | random | 1000 x 32 | haystack | `emeans-gpu-triton-fp32` | 0.0156 [0.015-0.0272] | 0.988 [0.973-2] | x0.02 | 0.014 [0.0135-0.0182] | 0.0305 [0.0288-0.032] | x0.46 | 0.00101 | 0.000478 |
| 3.2e4 | random | 1000 x 32 | haystack | `emeans-gpu-triton-bf16` | 0.0156 [0.015-0.0272] | 0.986 [0.969-1.01] | x0.02 | 0.014 [0.0135-0.0182] | 0.0335 [0.0297-0.0349] | x0.42 | 0.00101 | 0.000552 |
| 3.2e4 | random | 1000 x 32 | p20-sample | `emeans-gpu-native-fp32` | 0.0363 [0.036-0.0367] | 1.88 [1.86-1.94] | x0.02 | 0.0341 [0.0337-0.0349] | 0.0491 [0.0463-0.0531] | x0.69 | 0.001 | 0.000596 |
| 3.2e4 | random | 1000 x 32 | p20-sample | `emeans-gpu-triton-fp32` | 0.0363 [0.036-0.0367] | 0.984 [0.975-1] | x0.04 | 0.0341 [0.0337-0.0349] | 0.0309 [0.0304-0.0324] | x1.10 | 0.001 | 0.000472 |
| 3.2e4 | random | 1000 x 32 | p20-sample | `emeans-gpu-triton-bf16` | 0.0363 [0.036-0.0367] | 0.978 [0.966-0.991] | x0.04 | 0.0341 [0.0337-0.0349] | 0.0319 [0.031-0.0364] | x1.07 | 0.001 | 0.000519 |
| 1.0e6 | cohere | 10000 x 100 | core | `emeans-gpu-native-fp32` | 0.412 [0.404-0.42] | 2.1 [2.08-2.12] | x0.20 | 0.415 [0.401-0.435] | 0.255 [0.254-0.261] | x1.63 | 0.00767 | 0.00196 |
| 1.0e6 | cohere | 10000 x 100 | core | `emeans-gpu-triton-fp32` | 0.412 [0.404-0.42] | 1.1 [1.07-1.11] | x0.37 | 0.415 [0.401-0.435] | 0.153 [0.151-0.167] | x2.72 | 0.00767 | 0.00193 |
| 1.0e6 | cohere | 10000 x 100 | core | `emeans-gpu-triton-bf16` | 0.412 [0.404-0.42] | 1.09 [1.08-1.11] | x0.38 | 0.415 [0.401-0.435] | 0.151 [0.148-0.153] | x2.76 | 0.00767 | 0.00196 |
| 1.0e6 | cohere | 10000 x 100 | haystack | `emeans-gpu-native-fp32` | 0.154 [0.146-0.169] | 1.91 [1.88-1.96] | x0.08 | 0.147 [0.145-0.162] | 0.0578 [0.0555-0.059] | x2.55 | 0.00788 | 0.00197 |
| 1.0e6 | cohere | 10000 x 100 | haystack | `emeans-gpu-triton-fp32` | 0.154 [0.146-0.169] | 0.979 [0.964-1.22] | x0.16 | 0.147 [0.145-0.162] | 0.0291 [0.0256-0.034] | x5.07 | 0.00788 | 0.00191 |
| 1.0e6 | cohere | 10000 x 100 | haystack | `emeans-gpu-triton-bf16` | 0.154 [0.146-0.169] | 0.969 [0.96-1.18] | x0.16 | 0.147 [0.145-0.162] | 0.0294 [0.0258-0.0305] | x5.01 | 0.00788 | 0.00196 |
| 1.0e6 | cohere | 10000 x 100 | p20-sample | `emeans-gpu-native-fp32` | 0.316 [0.305-0.34] | 2 [1.98-2.05] | x0.16 | 0.319 [0.303-0.374] | 0.158 [0.156-0.159] | x2.03 | 0.00775 | 0.00199 |
| 1.0e6 | cohere | 10000 x 100 | p20-sample | `emeans-gpu-triton-fp32` | 0.316 [0.305-0.34] | 0.999 [0.982-1.02] | x0.32 | 0.319 [0.303-0.374] | 0.0512 [0.0449-0.0519] | x6.23 | 0.00775 | 0.00191 |
| 1.0e6 | cohere | 10000 x 100 | p20-sample | `emeans-gpu-triton-bf16` | 0.316 [0.305-0.34] | 1 [0.984-1.02] | x0.32 | 0.319 [0.303-0.374] | 0.0505 [0.0442-0.0518] | x6.32 | 0.00775 | 0.00193 |
| 1.0e6 | random | 10000 x 100 | core | `emeans-gpu-native-fp32` | 0.427 [0.417-0.437] | 2.13 [2.08-2.17] | x0.20 | 0.431 [0.423-0.44] | 0.261 [0.258-0.263] | x1.65 | 0.00898 | 0.00241 |
| 1.0e6 | random | 10000 x 100 | core | `emeans-gpu-triton-fp32` | 0.427 [0.417-0.437] | 1.1 [1.08-1.11] | x0.39 | 0.431 [0.423-0.44] | 0.149 [0.141-0.157] | x2.90 | 0.00898 | 0.00195 |
| 1.0e6 | random | 10000 x 100 | core | `emeans-gpu-triton-bf16` | 0.427 [0.417-0.437] | 1.1 [1.08-1.11] | x0.39 | 0.431 [0.423-0.44] | 0.144 [0.135-0.153] | x3.00 | 0.00898 | 0.00202 |
| 1.0e6 | random | 10000 x 100 | haystack | `emeans-gpu-native-fp32` | 0.155 [0.148-0.169] | 1.9 [1.88-1.94] | x0.08 | 0.148 [0.142-0.178] | 0.0584 [0.0553-0.059] | x2.54 | 0.00893 | 0.00227 |
| 1.0e6 | random | 10000 x 100 | haystack | `emeans-gpu-triton-fp32` | 0.155 [0.148-0.169] | 0.982 [0.964-1.4] | x0.16 | 0.148 [0.142-0.178] | 0.0256 [0.0231-0.0265] | x5.81 | 0.00893 | 0.00196 |
| 1.0e6 | random | 10000 x 100 | haystack | `emeans-gpu-triton-bf16` | 0.155 [0.148-0.169] | 0.972 [0.957-1.2] | x0.16 | 0.148 [0.142-0.178] | 0.0273 [0.0233-0.0291] | x5.44 | 0.00893 | 0.00201 |
| 1.0e6 | random | 10000 x 100 | p20-sample | `emeans-gpu-native-fp32` | 0.341 [0.321-0.368] | 2 [1.98-2.07] | x0.17 | 0.332 [0.312-0.388] | 0.163 [0.161-0.167] | x2.03 | 0.00897 | 0.00228 |
| 1.0e6 | random | 10000 x 100 | p20-sample | `emeans-gpu-triton-fp32` | 0.341 [0.321-0.368] | 0.999 [0.988-1.08] | x0.34 | 0.332 [0.312-0.388] | 0.0458 [0.0423-0.0491] | x7.26 | 0.00897 | 0.00196 |
| 1.0e6 | random | 10000 x 100 | p20-sample | `emeans-gpu-triton-bf16` | 0.341 [0.321-0.368] | 0.991 [0.976-1.01] | x0.34 | 0.332 [0.312-0.388] | 0.0444 [0.0413-0.0452] | x7.47 | 0.00897 | 0.00203 |
| 1.0e7 | cohere | 10000 x 1000 | core | `emeans-gpu-native-fp32` | 2.41 [2.26-2.63] | 2.81 [2.78-2.9] | x0.86 | 2.51 [2.29-2.57] | 0.967 [0.939-0.996] | x2.60 | 0.0643 | 0.00398 |
| 1.0e7 | cohere | 100000 x 100 | core | `emeans-gpu-native-fp32` | 4.34 [4.23-4.42] | 4.66 [4.64-4.71] | x0.93 | 4.34 [4.24-4.4] | 2.7 [2.68-2.74] | x1.61 | 0.0771 | 0.016 |
| 1.0e7 | cohere | 10000 x 1000 | core | `emeans-gpu-triton-fp32` | 2.41 [2.26-2.63] | 1.83 [1.77-1.87] | x1.31 | 2.51 [2.29-2.57] | 0.864 [0.853-0.944] | x2.91 | 0.0643 | 0.00434 |
| 1.0e7 | cohere | 100000 x 100 | core | `emeans-gpu-triton-fp32` | 4.34 [4.23-4.42] | 2.69 [2.67-2.71] | x1.61 | 4.34 [4.24-4.4] | 1.53 [1.52-1.54] | x2.83 | 0.0771 | 0.0161 |
| 1.0e7 | cohere | 10000 x 1000 | core | `emeans-gpu-triton-bf16` | 2.41 [2.26-2.63] | 1.76 [1.73-1.81] | x1.37 | 2.51 [2.29-2.57] | 0.866 [0.798-0.941] | x2.90 | 0.0643 | 0.00434 |
| 1.0e7 | cohere | 100000 x 100 | core | `emeans-gpu-triton-bf16` | 4.34 [4.23-4.42] | 2.65 [2.62-2.69] | x1.64 | 4.34 [4.24-4.4] | 1.48 [1.48-1.52] | x2.92 | 0.0771 | 0.0163 |
| 1.0e7 | cohere | 10000 x 1000 | haystack | `emeans-gpu-native-fp32` | 0.489 [0.475-0.526] | 1.92 [1.9-1.96] | x0.25 | 0.484 [0.462-0.529] | 0.0819 [0.081-0.0835] | x5.91 | 0.0582 | 0.00394 |
| 1.0e7 | cohere | 100000 x 100 | haystack | `emeans-gpu-native-fp32` | 0.684 [0.673-0.756] | 2.34 [2.32-2.46] | x0.29 | 0.685 [0.678-0.716] | 0.363 [0.361-0.365] | x1.89 | 0.0776 | 0.0162 |
| 1.0e7 | cohere | 10000 x 1000 | haystack | `emeans-gpu-triton-fp32` | 0.489 [0.475-0.526] | 1 [0.991-1.03] | x0.49 | 0.484 [0.462-0.529] | 0.0584 [0.0576-0.0591] | x8.29 | 0.0582 | 0.00434 |
| 1.0e7 | cohere | 100000 x 100 | haystack | `emeans-gpu-triton-fp32` | 0.684 [0.673-0.756] | 1.23 [1.22-1.25] | x0.56 | 0.685 [0.678-0.716] | 0.0665 [0.066-0.0667] | x10.30 | 0.0776 | 0.0161 |
| 1.0e7 | cohere | 10000 x 1000 | haystack | `emeans-gpu-triton-bf16` | 0.489 [0.475-0.526] | 0.976 [0.956-0.994] | x0.50 | 0.484 [0.462-0.529] | 0.0304 [0.0291-0.0312] | x15.91 | 0.0582 | 0.00438 |
| 1.0e7 | cohere | 100000 x 100 | haystack | `emeans-gpu-triton-bf16` | 0.684 [0.673-0.756] | 1.23 [1.22-1.25] | x0.56 | 0.685 [0.678-0.716] | 0.0607 [0.0604-0.062] | x11.28 | 0.0776 | 0.0163 |
| 1.0e7 | cohere | 10000 x 1000 | p20-sample | `emeans-gpu-native-fp32` | 1.57 [1.53-1.63] | 2.05 [2.03-2.09] | x0.76 | 1.65 [1.52-1.69] | 0.206 [0.201-0.209] | x8.04 | 0.0644 | 0.00398 |
| 1.0e7 | cohere | 100000 x 100 | p20-sample | `emeans-gpu-native-fp32` | 2.95 [2.92-3.01] | 3.32 [3.3-3.35] | x0.89 | 2.97 [2.9-3.03] | 1.35 [1.34-1.35] | x2.21 | 0.0732 | 0.0161 |
| 1.0e7 | cohere | 10000 x 1000 | p20-sample | `emeans-gpu-triton-fp32` | 1.57 [1.53-1.63] | 1.04 [1.03-1.07] | x1.50 | 1.65 [1.52-1.69] | 0.1 [0.1-0.102] | x16.48 | 0.0644 | 0.00433 |
| 1.0e7 | cohere | 100000 x 100 | p20-sample | `emeans-gpu-triton-fp32` | 2.95 [2.92-3.01] | 1.36 [1.35-1.37] | x2.17 | 2.97 [2.9-3.03] | 0.198 [0.198-0.199] | x14.99 | 0.0732 | 0.0162 |
| 1.0e7 | cohere | 10000 x 1000 | p20-sample | `emeans-gpu-triton-bf16` | 1.57 [1.53-1.63] | 0.984 [0.976-1.02] | x1.59 | 1.65 [1.52-1.69] | 0.045 [0.0444-0.0456] | x36.73 | 0.0644 | 0.00437 |
| 1.0e7 | cohere | 100000 x 100 | p20-sample | `emeans-gpu-triton-bf16` | 2.95 [2.92-3.01] | 1.31 [1.3-1.33] | x2.25 | 2.97 [2.9-3.03] | 0.158 [0.158-0.159] | x18.77 | 0.0732 | 0.0163 |
| 1.0e7 | random | 10000 x 1000 | core | `emeans-gpu-native-fp32` | 2.39 [2.24-2.43] | 2.8 [2.78-2.86] | x0.85 | 2.42 [2.24-2.53] | 0.966 [0.943-1.01] | x2.51 | 0.0661 | 0.00438 |
| 1.0e7 | random | 100000 x 100 | core | `emeans-gpu-native-fp32` | 4.33 [4.29-4.39] | 4.73 [4.7-4.76] | x0.92 | 4.35 [4.29-4.42] | 2.76 [2.75-2.79] | x1.58 | 0.0811 | 0.0188 |
| 1.0e7 | random | 10000 x 1000 | core | `emeans-gpu-triton-fp32` | 2.39 [2.24-2.43] | 1.8 [1.76-1.87] | x1.33 | 2.42 [2.24-2.53] | 0.86 [0.851-0.902] | x2.82 | 0.0661 | 0.00457 |
| 1.0e7 | random | 100000 x 100 | core | `emeans-gpu-triton-fp32` | 4.33 [4.29-4.39] | 2.7 [2.68-2.73] | x1.60 | 4.35 [4.29-4.42] | 1.54 [1.52-1.58] | x2.83 | 0.0811 | 0.0166 |
| 1.0e7 | random | 10000 x 1000 | core | `emeans-gpu-triton-bf16` | 2.39 [2.24-2.43] | 1.76 [1.73-1.83] | x1.36 | 2.42 [2.24-2.53] | 0.862 [0.821-0.905] | x2.81 | 0.0661 | 0.00455 |
| 1.0e7 | random | 100000 x 100 | core | `emeans-gpu-triton-bf16` | 4.33 [4.29-4.39] | 2.63 [2.62-2.71] | x1.65 | 4.35 [4.29-4.42] | 1.49 [1.49-1.6] | x2.91 | 0.0811 | 0.0166 |
| 1.0e7 | random | 10000 x 1000 | haystack | `emeans-gpu-native-fp32` | 0.444 [0.434-0.453] | 1.92 [1.9-1.98] | x0.23 | 0.443 [0.427-0.454] | 0.0812 [0.0797-0.083] | x5.45 | 0.0602 | 0.00427 |
| 1.0e7 | random | 100000 x 100 | haystack | `emeans-gpu-native-fp32` | 0.78 [0.747-0.845] | 2.37 [2.32-2.41] | x0.33 | 0.782 [0.746-0.879] | 0.374 [0.372-0.377] | x2.09 | 0.082 | 0.0189 |
| 1.0e7 | random | 10000 x 1000 | haystack | `emeans-gpu-triton-fp32` | 0.444 [0.434-0.453] | 1.01 [0.987-1.05] | x0.44 | 0.443 [0.427-0.454] | 0.0565 [0.0561-0.0576] | x7.84 | 0.0602 | 0.00453 |
| 1.0e7 | random | 100000 x 100 | haystack | `emeans-gpu-triton-fp32` | 0.78 [0.747-0.845] | 1.23 [1.22-1.24] | x0.63 | 0.782 [0.746-0.879] | 0.0671 [0.0668-0.0676] | x11.66 | 0.082 | 0.0166 |
| 1.0e7 | random | 10000 x 1000 | haystack | `emeans-gpu-triton-bf16` | 0.444 [0.434-0.453] | 0.979 [0.96-0.992] | x0.45 | 0.443 [0.427-0.454] | 0.0274 [0.0271-0.0283] | x16.12 | 0.0602 | 0.0045 |
| 1.0e7 | random | 100000 x 100 | haystack | `emeans-gpu-triton-bf16` | 0.78 [0.747-0.845] | 1.22 [1.2-1.25] | x0.64 | 0.782 [0.746-0.879] | 0.06 [0.0594-0.0606] | x13.05 | 0.082 | 0.0166 |
| 1.0e7 | random | 10000 x 1000 | p20-sample | `emeans-gpu-native-fp32` | 1.53 [1.48-1.59] | 2.05 [2.04-2.08] | x0.74 | 1.59 [1.47-1.61] | 0.211 [0.205-0.213] | x7.56 | 0.0663 | 0.00437 |
| 1.0e7 | random | 100000 x 100 | p20-sample | `emeans-gpu-native-fp32` | 2.99 [2.9-3.12] | 3.38 [3.35-3.41] | x0.88 | 2.99 [2.95-3.13] | 1.41 [1.4-1.41] | x2.12 | 0.0821 | 0.0189 |
| 1.0e7 | random | 10000 x 1000 | p20-sample | `emeans-gpu-triton-fp32` | 1.53 [1.48-1.59] | 1.05 [1.03-1.07] | x1.46 | 1.59 [1.47-1.61] | 0.0985 [0.0982-0.0996] | x16.17 | 0.0663 | 0.00449 |
| 1.0e7 | random | 100000 x 100 | p20-sample | `emeans-gpu-triton-fp32` | 2.99 [2.9-3.12] | 1.35 [1.33-1.37] | x2.21 | 2.99 [2.95-3.13] | 0.193 [0.193-0.195] | x15.45 | 0.0821 | 0.0166 |
| 1.0e7 | random | 10000 x 1000 | p20-sample | `emeans-gpu-triton-bf16` | 1.53 [1.48-1.59] | 0.993 [0.97-1.01] | x1.54 | 1.59 [1.47-1.61] | 0.0421 [0.0411-0.0431] | x37.88 | 0.0663 | 0.00451 |
| 1.0e7 | random | 100000 x 100 | p20-sample | `emeans-gpu-triton-bf16` | 2.99 [2.9-3.12] | 1.31 [1.3-1.33] | x2.28 | 2.99 [2.95-3.13] | 0.152 [0.151-0.152] | x19.67 | 0.0821 | 0.0167 |
| 1.0e8 | cohere | 100000 x 1024 | (main grid) | `emeans-gpu-native-fp32` | 3.9 [3.9-3.9] | 2.62 [2.62-2.62] | x1.48 | 3.93 [3.93-3.93] | 0.478 [0.478-0.478] | x8.21 | 0.663 | 0.0356 |
| 1.0e8 | cohere | 100000 x 1024 | (main grid) | `emeans-gpu-triton-fp32` | 3.9 [3.9-3.9] | 1.52 [1.52-1.52] | x2.56 | 3.93 [3.93-3.93] | 0.197 [0.197-0.197] | x19.96 | 0.663 | 0.0372 |
| 1.0e8 | cohere | 100000 x 1024 | (main grid) | `emeans-gpu-triton-bf16` | 3.9 [3.9-3.9] | 1.44 [1.44-1.44] | x2.71 | 3.93 [3.93-3.93] | 0.0851 [0.0851-0.0851] | x46.15 | 0.663 | 0.0376 |
| 4.1e8 | cohere | 100000 x 4096 | (main grid) | `emeans-gpu-native-fp32` | 14.6 [14.6-14.6] | 3.01 [3.01-3.01] | x4.84 | 14.5 [14.5-14.5] | 0.89 [0.89-0.89] | x16.31 | 2.69 | 0.103 |
| 4.1e8 | cohere | 100000 x 4096 | (main grid) | `emeans-gpu-triton-fp32` | 14.6 [14.6-14.6] | 1.95 [1.95-1.95] | x7.47 | 14.5 [14.5-14.5] | 0.654 [0.654-0.654] | x22.17 | 2.69 | 0.11 |
| 4.1e8 | cohere | 100000 x 4096 | (main grid) | `emeans-gpu-triton-bf16` | 14.6 [14.6-14.6] | 1.49 [1.49-1.49] | x9.82 | 14.5 [14.5-14.5] | 0.168 [0.168-0.168] | x86.28 | 2.69 | 0.111 |
| 1.0e9 | cohere | 1000000 x 1024 | (main grid) | `emeans-gpu-native-fp32` | 35.7 [35.7-35.7] | 6.29 [6.29-6.29] | x5.67 | 36.5 [36.5-36.5] | 4.31 [4.31-4.31] | x8.47 | 6.7 | 0.319 |
| 1.0e9 | cohere | 1000000 x 1024 | (main grid) | `emeans-gpu-triton-fp32` | 35.7 [35.7-35.7] | 2.95 [2.95-2.95] | x12.09 | 36.5 [36.5-36.5] | 1.55 [1.55-1.55] | x23.60 | 6.7 | 0.371 |
| 1.0e9 | cohere | 1000000 x 1024 | (main grid) | `emeans-gpu-triton-bf16` | 35.7 [35.7-35.7] | 1.89 [1.89-1.89] | x18.90 | 36.5 [36.5-36.5] | 0.566 [0.566-0.566] | x64.53 | 6.7 | 0.372 |
| 1.6e9 | cohere | 100000 x 16384 | (main grid) | `emeans-gpu-native-fp32` | 60 [60-60] | 4.64 [4.64-4.64] | x12.94 | 60.2 [60.2-60.2] | 2.44 [2.44-2.44] | x24.67 | 11.7 | 0.363 |
| 1.6e9 | cohere | 100000 x 16384 | (main grid) | `emeans-gpu-triton-fp32` | 60 [60-60] | 3.61 [3.61-3.61] | x16.63 | 60.2 [60.2-60.2] | 2.38 [2.38-2.38] | x25.27 | 11.7 | 0.409 |
| 1.6e9 | cohere | 100000 x 16384 | (main grid) | `emeans-gpu-triton-bf16` | 60 [60-60] | 1.69 [1.69-1.69] | x35.54 | 60.2 [60.2-60.2] | 0.394 [0.394-0.394] | x152.73 | 11.7 | 0.407 |
| 4.1e9 | cohere | 1000000 x 4096 | (main grid) | `emeans-gpu-native-fp32` | 137 [137-137] | 9.92 [9.92-9.92] | x13.82 | 138 [138-138] | 7.87 [7.87-7.87] | x17.52 | 26.7 | 1.02 |
| 4.1e9 | cohere | 1000000 x 4096 | (main grid) | `emeans-gpu-triton-fp32` | 137 [137-137] | 6.26 [6.26-6.26] | x21.89 | 138 [138-138] | 5.04 [5.04-5.04] | x27.37 | 26.7 | 1.09 |
| 4.1e9 | cohere | 1000000 x 4096 | (main grid) | `emeans-gpu-triton-bf16` | 137 [137-137] | 2.27 [2.27-2.27] | x60.47 | 138 [138-138] | 0.967 [0.967-0.967] | x142.56 | 26.7 | 1.09 |
| 6.6e9 | cohere | 100000 x 65536 | (main grid) | `emeans-gpu-native-fp32` | 230 [230-230] | 10.7 [10.7-10.7] | x21.36 | 229 [229-229] | 8.55 [8.55-8.55] | x26.82 | 45.7 | 1.39 |
| 6.6e9 | cohere | 100000 x 65536 | (main grid) | `emeans-gpu-triton-fp32` | 230 [230-230] | 11.1 [11.1-11.1] | x20.65 | 229 [229-229] | 11.3 [11.3-11.3] | x20.26 | 45.7 | 1.69 |
| 6.6e9 | cohere | 100000 x 65536 | (main grid) | `emeans-gpu-triton-bf16` | 230 [230-230] | 2.69 [2.69-2.69] | x85.41 | 229 [229-229] | 1.43 [1.43-1.43] | x160.47 | 45.7 | 1.69 |
| 1.6e10 (>= 1e10) | cohere | 1000000 x 16384 | (main grid) | `emeans-gpu-native-fp32` | 597 [597-597] | 21.3 [21.3-21.3] | x28.04 | - | 19.2 [19.2-19.2] | - | - | 3.09 |
| 1.6e10 (>= 1e10) | cohere | 1000000 x 16384 | (main grid) | `emeans-gpu-triton-fp32` | 597 [597-597] | 21.1 [21.1-21.1] | x28.23 | - | 20 [20-20] | - | - | 4 |
| 1.6e10 (>= 1e10) | cohere | 1000000 x 16384 | (main grid) | `emeans-gpu-triton-bf16` | 597 [597-597] | 3.92 [3.92-3.92] | x152.37 | - | 2.66 [2.66-2.66] | - | - | 3.99 |
| 6.6e10 (>= 1e10) | cohere | 1000000 x 65536 | (main grid) | `emeans-gpu-native-fp32` | 2240 [2240-2240] | 75.3 [75.3-75.3] | x29.74 | - | 73.2 [73.2-73.2] | - | - | 13.7 |
| 6.6e10 (>= 1e10) | cohere | 1000000 x 65536 | (main grid) | `emeans-gpu-triton-fp32` | 2240 [2240-2240] | 78.6 [78.6-78.6] | x28.50 | - | 77.5 [77.5-77.5] | - | - | 16.3 |
| 6.6e10 (>= 1e10) | cohere | 1000000 x 65536 | (main grid) | `emeans-gpu-triton-bf16` | 2240 [2240-2240] | 10.5 [10.5-10.5] | x212.77 | - | 9.19 [9.19-9.19] | - | - | 15.7 |

With the defaults of emeans-haystack 0.2.0 (`p20-sample` at the small sizes, the main grid above):

- `emeans-gpu-native-fp32`: warm, faster than the CPU at every measured n x k from 1.0e6; not at 3.2e4. Cold, faster than the CPU at every measured n x k from 1.0e8; not at 1.0e7.
- `emeans-gpu-triton-fp32`: warm, faster than the CPU at every measured n x k, from 3.2e4. Cold, faster than the CPU at every measured n x k from 1.0e7; not at 1.0e6.
- `emeans-gpu-triton-bf16`: warm, faster than the CPU at every measured n x k from 1.0e6; not at 3.2e4. Cold, faster than the CPU at every measured n x k from 1.0e7; not at 1.0e6.

Nothing was measured between n x k = 1.0e7 and 1.0e8, so the threshold between them is not located by these runs.

One AMD RX 9060 XT is the only GPU measured; no other GPU was tested.

### Notes

- Random data has no clusters, so the conclusions come from Cohere; random data is for speed.
- The seeds (10 at the small sizes, 1 at the existing ones) change the fit, not the data: each size uses one fixed data sample.
- With the same seed, sampling and k-means++ do not start from the same rows, and the CPU and the GPU may sample different rows.
- GPU fits are not bit-reproducible: the same seed on the GPU can give another fit.
- Warm GPU times of the spot check and of the defaults grid: the host-to-device copy added to them is the copy of the cold fit, because the copy of the warm fit was not saved. That copy is at most 26 % of a warm time in a row (Triton BF16, 100000 x 100, 5 passes) and under 10 % in most rows, so the warm times are off by less than that wherever the warm copy was the shorter one. Cold times, objectives and the published figures of November 2026 are not affected. The recording is fixed for later runs; these cells were not rerun (owner, 2026-12-12).
- No import is timed at the small sizes. At the existing sizes the CPU methods are timed with their imports, and the GPU methods without the import of PyTorch, so cold times of the two parts are not comparable with each other.
- CPU fits at 1000 x 32 are single-threaded in emeans-core.
- One AMD RX 9060 XT is the only GPU measured.

### emeans-rocm 0.2.5 vs 0.2.6

Both versions ran the same Triton cells with the same seeds and starting centroids. emeans-haystack passes `unused_threshold=0.1` (mass-based revival), which equals the default of 0.2.5, so the 0.2.5 records (made with no explicit threshold) and the 0.2.6 records use the same revival rule. `emeans-rocm` 0.2.6 places revived centroids along the donor's long axis (upstream faiss change #5975), so centroids can still differ. The 0.2.5 records are kept in `results/speed-emeans-rocm-0.2.5.jsonl` and `results/precision-emeans-rocm-0.2.5.jsonl`; the ARI figures come from `compare_versions.py`.

- Speed: 372 matching records. Warm time ratio 0.2.6 / 0.2.5, median 0.85 [0.26-1.27]. Cold time ratio, median 0.99 [0.79-1.78].
- bf16 main-cell objectives: largest difference 0.378 %, 7 of 48 records within 0.01 %.
- fp32 main-cell objectives: largest difference 1.342 %, 11 of 48 records within 0.01 %.
- Main-cell objectives, all precisions: 0.2.6 lower than 0.2.5 in 71 of 96 records; largest difference -1.342 % (emeans-gpu-triton-fp32 cohere 100k x 65536, 1.5 rows per centroid).

| method | cell | kind | passes | objective 0.2.5 | objective 0.2.6 | difference | inside 0.2.5 seed range | warm ratio | cold ratio | ARI 0.2.6 vs 0.2.5 |
|---|---|---|---|---|---|---|---|---|---|---|
| emeans-gpu-triton-bf16 | cohere 100k x 1024 | main | default | 0.23717 | 0.23713 | -0.016 % | yes | 0.43 | 1.01 | 0.3937 |
| emeans-gpu-triton-bf16 | cohere 100k x 16384 | main | default | 0.16554 | 0.16535 | -0.109 % | no | 0.93 | 0.97 | - |
| emeans-gpu-triton-bf16 | cohere 100k x 4096 | main | default | 0.20997 | 0.20971 | -0.123 % | no | 0.69 | 0.99 | 0.2701 |
| emeans-gpu-triton-bf16 | cohere 100k x 4096 | sweep | 1 | 0.22642 | 0.22668 | +0.114 % | no | 1.11 | 0.98 | - |
| emeans-gpu-triton-bf16 | cohere 100k x 4096 | sweep | 10 | 0.20829 | 0.20803 | -0.127 % | no | 0.56 | 0.92 | - |
| emeans-gpu-triton-bf16 | cohere 100k x 4096 | sweep | 2 | 0.21449 | 0.21434 | -0.072 % | no | 0.91 | 1.00 | - |
| emeans-gpu-triton-bf16 | cohere 100k x 4096 | sweep | 25 | 0.20727 | 0.20699 | -0.135 % | no | 0.49 | 0.80 | - |
| emeans-gpu-triton-bf16 | cohere 100k x 4096 | sweep | 5 | 0.20997 | 0.20971 | -0.123 % | no | 0.69 | 1.01 | - |
| emeans-gpu-triton-bf16 | cohere 100k x 65536 | main | default | 0.066313 | 0.066163 | -0.226 % | no | 1.14 | 1.03 | - |
| emeans-gpu-triton-bf16 | cohere 1M x 1024 | main | default | 0.23947 | 0.23949 | +0.007 % | yes | 0.27 | 1.14 | - |
| emeans-gpu-triton-bf16 | cohere 1M x 16384 | main | default | 0.18567 | 0.18551 | -0.088 % | no | 0.73 | 1.20 | - |
| emeans-gpu-triton-bf16 | cohere 1M x 16384 | sweep | 1 | 0.19689 | 0.19628 | -0.309 % | no | 0.80 | 1.67 | - |
| emeans-gpu-triton-bf16 | cohere 1M x 16384 | sweep | 10 | 0.18451 | 0.18449 | -0.009 % | yes | 0.71 | 0.98 | - |
| emeans-gpu-triton-bf16 | cohere 1M x 16384 | sweep | 2 | 0.18882 | 0.18851 | -0.163 % | no | 0.81 | 1.52 | - |
| emeans-gpu-triton-bf16 | cohere 1M x 16384 | sweep | 25 | 0.18378 | 0.18379 | +0.005 % | yes | 0.68 | 0.79 | - |
| emeans-gpu-triton-bf16 | cohere 1M x 16384 | sweep | 5 | 0.18567 | 0.18551 | -0.088 % | no | 0.73 | 1.17 | - |
| emeans-gpu-triton-bf16 | cohere 1M x 4096 | main | default | 0.21667 | 0.21663 | -0.019 % | no | 0.44 | 1.22 | - |
| emeans-gpu-triton-bf16 | cohere 1M x 65536 | main | default | 0.15397 | 0.15346 | -0.335 % | no | 0.96 | 1.10 | - |
| emeans-gpu-triton-bf16 | random 100k x 1024 | main | default | 743.91 | 743.83 | -0.010 % | no | 0.40 | 0.95 | 0.0006 |
| emeans-gpu-triton-bf16 | random 100k x 16384 | main | default | 666.72 | 664.89 | -0.274 % | no | 0.89 | 0.96 | - |
| emeans-gpu-triton-bf16 | random 100k x 4096 | main | default | 713.2 | 713.47 | +0.039 % | no | 0.68 | 0.99 | 0.0005 |
| emeans-gpu-triton-bf16 | random 100k x 4096 | sweep | 1 | 725.26 | 726.21 | +0.131 % | no | 1.17 | 1.01 | - |
| emeans-gpu-triton-bf16 | random 100k x 4096 | sweep | 10 | 713.71 | 713.41 | -0.043 % | no | 0.55 | 0.92 | - |
| emeans-gpu-triton-bf16 | random 100k x 4096 | sweep | 2 | 716.85 | 718.17 | +0.184 % | no | 0.85 | 0.94 | - |
| emeans-gpu-triton-bf16 | random 100k x 4096 | sweep | 25 | 713.47 | 712.9 | -0.080 % | no | 0.49 | 0.81 | - |
| emeans-gpu-triton-bf16 | random 100k x 4096 | sweep | 5 | 713.2 | 713.47 | +0.039 % | no | 0.68 | 0.98 | - |
| emeans-gpu-triton-bf16 | random 100k x 65536 | main | default | 334.98 | 335.22 | +0.071 % | yes | 1.11 | 1.03 | - |
| emeans-gpu-triton-bf16 | random 1M x 1024 | main | default | 754.5 | 754.5 | -0.001 % | no | 0.26 | 1.28 | - |
| emeans-gpu-triton-bf16 | random 1M x 16384 | main | default | 731.98 | 731.92 | -0.009 % | no | 0.72 | 1.12 | - |
| emeans-gpu-triton-bf16 | random 1M x 4096 | main | default | 747.51 | 747.41 | -0.013 % | no | 0.43 | 1.13 | - |
| emeans-gpu-triton-bf16 | random 1M x 65536 | main | default | 688.66 | 689.56 | +0.130 % | no | 0.95 | 1.09 | - |
| emeans-gpu-triton-fp32 | cohere 100k x 1024 | main | default | 0.23711 | 0.23717 | +0.027 % | no | 0.65 | 1.00 | 0.3950 |
| emeans-gpu-triton-fp32 | cohere 100k x 16384 | main | default | 0.16542 | 0.16526 | -0.094 % | no | 0.98 | 0.95 | - |
| emeans-gpu-triton-fp32 | cohere 100k x 4096 | main | default | 0.20978 | 0.20975 | -0.013 % | no | 0.91 | 0.99 | 0.2703 |
| emeans-gpu-triton-fp32 | cohere 100k x 4096 | sweep | 1 | 0.22619 | 0.22681 | +0.276 % | no | 1.07 | 0.98 | - |
| emeans-gpu-triton-fp32 | cohere 100k x 4096 | sweep | 10 | 0.20826 | 0.208 | -0.124 % | no | 0.85 | 0.93 | - |
| emeans-gpu-triton-fp32 | cohere 100k x 4096 | sweep | 2 | 0.21436 | 0.21444 | +0.039 % | yes | 0.96 | 0.97 | - |
| emeans-gpu-triton-fp32 | cohere 100k x 4096 | sweep | 25 | 0.2071 | 0.20701 | -0.046 % | no | 0.81 | 0.87 | - |
| emeans-gpu-triton-fp32 | cohere 100k x 4096 | sweep | 5 | 0.20985 | 0.20975 | -0.050 % | no | 0.91 | 0.98 | - |
| emeans-gpu-triton-fp32 | cohere 100k x 65536 | main | default | 0.06626 | 0.065477 | -1.182 % | no | 1.02 | 1.12 | - |
| emeans-gpu-triton-fp32 | cohere 1M x 1024 | main | default | 0.23951 | 0.23947 | -0.017 % | yes | 0.54 | 1.10 | - |
| emeans-gpu-triton-fp32 | cohere 1M x 16384 | main | default | 0.1857 | 0.18553 | -0.093 % | no | 0.95 | 1.02 | - |
| emeans-gpu-triton-fp32 | cohere 1M x 16384 | sweep | 1 | 0.19686 | 0.19627 | -0.299 % | no | 1.00 | 1.24 | - |
| emeans-gpu-triton-fp32 | cohere 1M x 16384 | sweep | 10 | 0.18456 | 0.18451 | -0.025 % | no | 0.94 | 0.97 | - |
| emeans-gpu-triton-fp32 | cohere 1M x 16384 | sweep | 2 | 0.18885 | 0.18842 | -0.230 % | no | 0.96 | 1.14 | - |
| emeans-gpu-triton-fp32 | cohere 1M x 16384 | sweep | 25 | 0.18377 | 0.18383 | +0.032 % | no | 0.92 | 0.94 | - |
| emeans-gpu-triton-fp32 | cohere 1M x 16384 | sweep | 5 | 0.1857 | 0.18553 | -0.090 % | no | 0.95 | 1.03 | - |
| emeans-gpu-triton-fp32 | cohere 1M x 4096 | main | default | 0.21667 | 0.21663 | -0.020 % | no | 0.78 | 1.03 | - |
| emeans-gpu-triton-fp32 | cohere 1M x 65536 | main | default | 0.15387 | 0.15345 | -0.278 % | no | 0.99 | 1.00 | - |
| emeans-gpu-triton-fp32 | random 100k x 1024 | main | default | 744.05 | 743.81 | -0.032 % | no | 0.66 | 0.91 | 0.0005 |
| emeans-gpu-triton-fp32 | random 100k x 16384 | main | default | 666.68 | 666.72 | +0.006 % | yes | 0.96 | 0.94 | - |
| emeans-gpu-triton-fp32 | random 100k x 4096 | main | default | 713.21 | 713.5 | +0.041 % | yes | 0.90 | 0.97 | 0.0005 |
| emeans-gpu-triton-fp32 | random 100k x 4096 | sweep | 1 | 725.23 | 726.19 | +0.132 % | no | 1.01 | 0.97 | - |
| emeans-gpu-triton-fp32 | random 100k x 4096 | sweep | 10 | 713.69 | 713.44 | -0.035 % | no | 0.84 | 0.94 | - |
| emeans-gpu-triton-fp32 | random 100k x 4096 | sweep | 2 | 716.79 | 718.23 | +0.201 % | no | 0.96 | 0.95 | - |
| emeans-gpu-triton-fp32 | random 100k x 4096 | sweep | 25 | 713.58 | 712.86 | -0.101 % | no | 0.80 | 0.87 | - |
| emeans-gpu-triton-fp32 | random 100k x 4096 | sweep | 5 | 713.25 | 713.5 | +0.036 % | yes | 0.90 | 0.96 | - |
| emeans-gpu-triton-fp32 | random 100k x 65536 | main | default | 335.34 | 334.9 | -0.129 % | no | 1.00 | 0.99 | - |
| emeans-gpu-triton-fp32 | random 1M x 1024 | main | default | 754.5 | 754.5 | -0.001 % | no | 0.54 | 0.96 | - |
| emeans-gpu-triton-fp32 | random 1M x 16384 | main | default | 732.01 | 731.89 | -0.015 % | no | 0.94 | 1.01 | - |
| emeans-gpu-triton-fp32 | random 1M x 4096 | main | default | 747.51 | 747.42 | -0.012 % | no | 0.78 | 1.04 | - |
| emeans-gpu-triton-fp32 | random 1M x 65536 | main | default | 688.67 | 689.59 | +0.133 % | no | 0.99 | 1.00 | - |

Assignment agreement (100k subset), median over seeds:

| method | cell | ARI 0.2.6 vs 0.2.5 | ARI between 0.2.5 seeds | ARI 0.2.5 rerun | objective in 0.2.5 range | ARI at least seed-to-seed |
|---|---|---|---|---|---|---|
| emeans-gpu-triton-fp32 | random 100k x 1024 | 0.0005 | 0.0005 | 0.0005 | yes | yes |
| emeans-gpu-triton-fp32 | random 100k x 4096 | 0.0005 | 0.0004 | 0.0005 | yes | yes |
| emeans-gpu-triton-bf16 | random 100k x 1024 | 0.0006 | 0.0005 | 1.0000 | no | yes |
| emeans-gpu-triton-bf16 | random 100k x 4096 | 0.0005 | 0.0004 | 1.0000 | no | yes |
| emeans-gpu-triton-fp32 | cohere 100k x 1024 | 0.3950 | 0.3824 | 0.4512 | yes | yes |
| emeans-gpu-triton-fp32 | cohere 100k x 4096 | 0.2703 | 0.2519 | 0.3407 | yes | yes |
| emeans-gpu-triton-bf16 | cohere 100k x 1024 | 0.3937 | 0.3861 | 1.0000 | yes | yes |
| emeans-gpu-triton-bf16 | cohere 100k x 4096 | 0.2701 | 0.2535 | 1.0000 | no | yes |

Baseline of the ARI part: the gate compared the ARI between versions at the same seed with the ARI between different 0.2.5 seeds. That baseline is weak: fits from one seed share their starting centroids, so the comparison leans towards passing, and a version change that moves assignments as much as a reseed still passes. The fair baseline is the same-seed 0.2.5 rerun (`ARI 0.2.5 rerun`). bf16 0.2.5 reruns are deterministic (ARI 1.0). fp32 0.2.5 reruns are not reproducible (same-seed ARI 0.34-0.45 on cohere). On cohere, 0.2.6 against 0.2.5 at the same seed gives an ARI of 0.27-0.40, about the agreement of a reseed (0.25-0.39 between 0.2.5 seeds). On random data (no cluster structure) the ARI between versions and between seeds is 0.0004-0.0006, chance level, so the ARI part compares noise there. The gate rule and its committed result (R-02) are kept as run.

- Precision: 48 matching records; 89 of 192 variant drift_gap medians differ by more than 0.005 between the versions.
- fp16: median share of documents in the same cluster as FP32, 0.2.5 0.209, 0.2.6 0.233.
- bf16: median share of documents in the same cluster as FP32, 0.2.5 0.207, 0.2.6 0.223.
- Precision reference objective: median relative difference 0.014 %.

emeans-rocm 0.2.6 has a median objective outside the min-max of the 3 seeds of 0.2.5 of the same cell in 52 cells (emeans-gpu-triton-bf16 cohere 100k x 16384 (main, default passes); emeans-gpu-triton-bf16 cohere 100k x 4096 (main, default passes); emeans-gpu-triton-bf16 cohere 100k x 4096 (sweep, 1.0 passes); emeans-gpu-triton-bf16 cohere 100k x 4096 (sweep, 10.0 passes); emeans-gpu-triton-bf16 cohere 100k x 4096 (sweep, 2.0 passes); emeans-gpu-triton-bf16 cohere 100k x 4096 (sweep, 25.0 passes); emeans-gpu-triton-bf16 cohere 100k x 4096 (sweep, 5.0 passes); emeans-gpu-triton-bf16 cohere 100k x 65536 (main, default passes); emeans-gpu-triton-bf16 cohere 1M x 16384 (main, default passes); emeans-gpu-triton-bf16 cohere 1M x 16384 (sweep, 1.0 passes) and more); the largest main-cell objective difference is bf16 0.378 %, fp32 1.342 %. The smoke gate passed its objective part in 5 of 8 settings and its ARI part in 8 of 8.

Gate and override: before the full 0.2.6 rerun, a smoke gate on the 100k subset (8 settings x 3 seeds) passed its assignment part in 8 of 8 settings and its objective part in 5 of 8; the 3 failures were all bf16 (two with a better objective than the 0.2.5 range, random k = 4096 worse by 0.020 against a 0.95 seed spread), so the gate result is a failure (exit 3). The owner then checked bf16 on 6 seeds: 0.2.6 is never worse than 0.2.5 there, and at random k = 1024 and Cohere k = 4096 it is better than every 0.2.5 value. On that evidence the owner overrode the gate on 2026-11-27 and the full rerun went ahead.

What this means for users: models saved with an earlier version load and assign unchanged, because assignment from saved centroids does not depend on the engine version. A refit on emeans-rocm 0.2.6 gives GPU centroids at d > 2 whose assignments (`cluster_id`s) differ from those of a 0.2.5 fit about as much as a different seed does (ARI paragraph above), because 0.2.6 places revived centroids differently (same revival rule, different split placement). The objectives stay close (main-cell objective lines above).

Timings, as measured: the Triton fit times of 0.2.6 are about those of 0.2.5 when cold (median ratio in the speed line above) and shorter when warm. The whole runs took longer: the grid 4 h 35 min against 3 h 58 min (about 16 %), the precision study 4964 s against about 4006 s (about 24 %). These wall times include everything around the fits and are not interpreted here; speed is not the claim of this page.

## Pass sweep

### cohere (spherical), n=100000, k=4096, n x k = 4.1e8

| method | passes | passes used | objective | cold s | warm s | seeds |
|---|---|---|---|---|---|---|
| emeans-cpu | 1 | 1 | 0.22581 | 3.86 | 3.68 | 3 |
| emeans-cpu | 2 | 2 | 0.21447 | 7.07 | 7.08 | 3 |
| emeans-cpu | 5 | 5 | 0.20978 | 18.5 | 17.4 | 3 |
| emeans-cpu | 10 | 10 | 0.20813 | 35 | 34.7 | 3 |
| emeans-cpu | 25 | 25 | 0.20711 | 85.5 | 84.8 | 3 |
| emeans-gpu-native-fp32 | 1 | 1 | 0.22637 | 2.1 | 0.166 | 3 |
| emeans-gpu-native-fp32 | 2 | 2 | 0.21435 | 2.2 | 0.287 | 3 |
| emeans-gpu-native-fp32 | 5 | 5 | 0.20981 | 2.55 | 0.633 | 3 |
| emeans-gpu-native-fp32 | 10 | 10 | 0.20821 | 3.1 | 1.2 | 3 |
| emeans-gpu-native-fp32 | 25 | 25 | 0.20713 | 4.86 | 2.92 | 3 |
| emeans-gpu-triton-bf16 | 1 | 1 | 0.22668 | 1.18 | 0.0741 | 3 |
| emeans-gpu-triton-bf16 | 2 | 2 | 0.21434 | 1.2 | 0.0889 | 3 |
| emeans-gpu-triton-bf16 | 5 | 5 | 0.20971 | 1.35 | 0.147 | 3 |
| emeans-gpu-triton-bf16 | 10 | 10 | 0.20803 | 1.43 | 0.224 | 3 |
| emeans-gpu-triton-bf16 | 25 | 25 | 0.20699 | 1.67 | 0.465 | 3 |
| emeans-gpu-triton-fp32 | 1 | 1 | 0.22681 | 1.29 | 0.228 | 3 |
| emeans-gpu-triton-fp32 | 2 | 2 | 0.21444 | 1.37 | 0.309 | 3 |
| emeans-gpu-triton-fp32 | 5 | 5 | 0.20975 | 1.77 | 0.633 | 3 |
| emeans-gpu-triton-fp32 | 10 | 10 | 0.208 | 2.27 | 1.1 | 3 |
| emeans-gpu-triton-fp32 | 25 | 25 | 0.20701 | 3.7 | 2.57 | 3 |
| faiss-lloyd | 1 | 1 | 0.22799 | 2.93 | 3.71 | 3 |
| faiss-lloyd | 2 | 2 | 0.22069 | 5.72 | 5.74 | 3 |
| faiss-lloyd | 5 | 5 | 0.21594 | 15.2 | 14.4 | 3 |
| faiss-lloyd | 10 | 10 | 0.21471 | 29.5 | 29.6 | 3 |
| faiss-lloyd | 25 | 25 | 0.21433 | 73.7 | 74 | 3 |
| sklearn-lloyd | 1 | 1 | 0.22799 | 2.41 | 2.07 | 3 |
| sklearn-lloyd | 2 | 2 | 0.22082 | 3.42 | 3.13 | 3 |
| sklearn-lloyd | 5 | 5 | 0.21608 | 6.43 | 6.14 | 3 |
| sklearn-lloyd | 10 | 10 | 0.21483 | 11.5 | 11.3 | 3 |
| sklearn-lloyd | 25 | 25 | 0.21448 | 26.8 | 26.6 | 3 |

### cohere (spherical), n=1000000, k=16384, n x k = 1.6e10 (>= 1e10)

| method | passes | passes used | objective | cold s | warm s | seeds |
|---|---|---|---|---|---|---|
| emeans-cpu | 1 | 1 | 0.19692 | 116 | 117 | 3 |
| emeans-cpu | 2 | 2 | 0.18894 | 231 | 231 | 3 |
| emeans-cpu | 5 | 5 | 0.18569 | 575 | - | 3 |
| emeans-cpu | 10 | 10 | 0.18461 | 1144 | - | 3 |
| emeans-cpu | 25 | 25 | 0.18377 | 2861 | - | 3 |
| emeans-gpu-native-fp32 | 1 | 1 | 0.19685 | 5.76 | 3.87 | 3 |
| emeans-gpu-native-fp32 | 2 | 2 | 0.18885 | 9.56 | 7.71 | 3 |
| emeans-gpu-native-fp32 | 5 | 5 | 0.18569 | 20.6 | 18.8 | 3 |
| emeans-gpu-native-fp32 | 10 | 10 | 0.18453 | 38.9 | 37.2 | 3 |
| emeans-gpu-native-fp32 | 25 | 25 | 0.18373 | 94 | 92.4 | 3 |
| emeans-gpu-triton-bf16 | 1 | 1 | 0.19628 | 3.14 | 0.576 | 3 |
| emeans-gpu-triton-bf16 | 2 | 2 | 0.18851 | 3.89 | 1.14 | 3 |
| emeans-gpu-triton-bf16 | 5 | 5 | 0.18551 | 5.32 | 2.47 | 3 |
| emeans-gpu-triton-bf16 | 10 | 10 | 0.18449 | 7.54 | 4.64 | 3 |
| emeans-gpu-triton-bf16 | 25 | 25 | 0.18379 | 13.9 | 11.3 | 3 |
| emeans-gpu-triton-fp32 | 1 | 1 | 0.19627 | 6.78 | 4.38 | 3 |
| emeans-gpu-triton-fp32 | 2 | 2 | 0.18842 | 11.1 | 8.37 | 3 |
| emeans-gpu-triton-fp32 | 5 | 5 | 0.18553 | 22.8 | 19.9 | 3 |
| emeans-gpu-triton-fp32 | 10 | 10 | 0.18451 | 41 | 38.7 | 3 |
| emeans-gpu-triton-fp32 | 25 | 25 | 0.18383 | 99 | 95.3 | 3 |
| faiss-lloyd | 1 | 1 | 0.20697 | 112 | 114 | 3 |
| faiss-lloyd | 2 | 2 | 0.19781 | 226 | 228 | 3 |
| faiss-lloyd | 5 | 5 | 0.19096 | 570 | - | 3 |
| faiss-lloyd | 10 | 10 | 0.18856 | 1154 | - | 3 |
| faiss-lloyd | 25 | 25 | 0.18746 | 2765 | - | 3 |

### random (euclidean), n=100000, k=4096, n x k = 4.1e8

| method | passes | passes used | objective | cold s | warm s | seeds |
|---|---|---|---|---|---|---|
| emeans-cpu | 1 | 1 | 725.55 | 3.24 | 3.33 | 3 |
| emeans-cpu | 2 | 2 | 716.73 | 6.36 | 6.4 | 3 |
| emeans-cpu | 5 | 5 | 713.15 | 15.7 | 15.8 | 3 |
| emeans-cpu | 10 | 10 | 713.67 | 31.3 | 31.2 | 3 |
| emeans-cpu | 25 | 25 | 713.45 | 76.9 | 76.7 | 3 |
| emeans-gpu-native-fp32 | 1 | 1 | 725.3 | 2.1 | 0.168 | 3 |
| emeans-gpu-native-fp32 | 2 | 2 | 716.7 | 2.2 | 0.283 | 3 |
| emeans-gpu-native-fp32 | 5 | 5 | 713.13 | 2.58 | 0.643 | 3 |
| emeans-gpu-native-fp32 | 10 | 10 | 713.66 | 3.01 | 1.1 | 3 |
| emeans-gpu-native-fp32 | 25 | 25 | 713.5 | 4.95 | 3.01 | 3 |
| emeans-gpu-triton-bf16 | 1 | 1 | 726.21 | 1.2 | 0.0732 | 3 |
| emeans-gpu-triton-bf16 | 2 | 2 | 718.17 | 1.18 | 0.0817 | 3 |
| emeans-gpu-triton-bf16 | 5 | 5 | 713.47 | 1.36 | 0.142 | 3 |
| emeans-gpu-triton-bf16 | 10 | 10 | 713.41 | 1.43 | 0.22 | 3 |
| emeans-gpu-triton-bf16 | 25 | 25 | 712.9 | 1.7 | 0.463 | 3 |
| emeans-gpu-triton-fp32 | 1 | 1 | 726.19 | 1.3 | 0.218 | 3 |
| emeans-gpu-triton-fp32 | 2 | 2 | 718.23 | 1.37 | 0.31 | 3 |
| emeans-gpu-triton-fp32 | 5 | 5 | 713.5 | 1.82 | 0.647 | 3 |
| emeans-gpu-triton-fp32 | 10 | 10 | 713.44 | 2.35 | 1.15 | 3 |
| emeans-gpu-triton-fp32 | 25 | 25 | 712.86 | 3.86 | 2.66 | 3 |
| faiss-lloyd | 1 | 1 | 722.2 | 2.62 | 2.71 | 3 |
| faiss-lloyd | 2 | 2 | 721.03 | 5.37 | 5.54 | 3 |
| faiss-lloyd | 5 | 5 | 720.22 | 13.4 | 13.6 | 3 |
| faiss-lloyd | 10 | 10 | 720 | 26.8 | 27.6 | 3 |
| faiss-lloyd | 25 | 25 | 719.94 | 68.1 | 68.2 | 3 |
| sklearn-lloyd | 1 | 1 | 722.2 | 2.2 | 1.94 | 3 |
| sklearn-lloyd | 2 | 2 | 721.03 | 3.45 | 2.97 | 3 |
| sklearn-lloyd | 5 | 5 | 720.22 | 5.99 | 5.7 | 3 |
| sklearn-lloyd | 10 | 10 | 720.01 | 10.6 | 10.6 | 3 |
| sklearn-lloyd | 25 | 25 | 719.94 | 25.8 | 24.8 | 3 |

## Cuts and choices

Every cut made to save time or memory, with its reason and what it hides. A setting is one (data, n, k); a cell is a setting run by one method; a cell-seed is one seed of a cell, with a cold and a warm record; a sweep point is one pass count of a sweep cell-seed.

| cut or choice | reason | what it hides |
|---|---|---|
| scikit-learn runs at 100k rows only (`METHOD_NS` in `run_grid.py`) | at 1M it would cost most of a 30-40 h CPU grid for a reference point `faiss-lloyd` already gives | scikit-learn speed and objective at 1M; there `faiss-lloyd` is the only Lloyd baseline |
| 60-minute cap per cell-seed (`DEFAULT_CAP_MIN`); a cell-seed whose one-pass probe estimate exceeds it is not run | one Lloyd cell-seed at 1M x 65536 would take about 3 h | not run: `faiss-lloyd` cohere 1M x 65536 (est. 3.0-3.1 h); CPU e-means ran it in 2232 s (37 min), GPU e-means in 11.9-81.1 s; `faiss-lloyd` random 1M x 65536 (est. 2.9-3.2 h); CPU e-means ran it in 2140 s (36 min), GPU e-means in 11.8-85.5 s. No Lloyd objective there, so no e-means vs Lloyd comparison |
| Warm repeat skipped for CPU cell-seeds estimated over 300 s (`WARM_MAX_S`) | a warm repeat would double the cost of the largest CPU cell-seeds | 60 warm records (42 main cell-seeds, 18 sweep points; emeans-cpu, faiss-lloyd, sklearn-lloyd); their cold times are shown |
| Pass sweep (1, 2, 5, 10, 25 passes) on 3 settings only (`SWEEP_CELLS`): random 100k x 4096, cohere 100k x 4096, cohere 1M x 16384 | each sweep point is a full run per method and seed | passes-to-objective at other settings; the main cells run fixed passes |
| `faiss.Kmeans` capped at `niter` 25; e-means at its default 5 passes | fixed, stated passes per method; a Lloyd pass at 1M x 16384 costs about 2 min on CPU | Lloyd at convergence at 1M: it was still improving (cohere 1M x 16384 10 -> 25 passes: 0.18856 -> 0.18746) |
| 3 seeds per cell (`SEEDS`) | cost | the spread is a min-max over 3 seeds, not a confidence interval |
| Precision study at k = 1024, 4096 only | cost (6 fits per precision cell-seed) | precision effects at larger k |
| 24 of 372 e-means cell-seeds ran more than 10 % slower per pass (cold) than the fastest seed of their cell, up to 76 % slower; all were kept, not rerun | seed-to-seed timing differences come from machine state; a rerun costs hours and would not remove them | per-pass timings of single seeds vary; objectives and pass counts are not affected |
| Cell-seeds 4-7 % slower than the clean 2026-11-26 reruns were kept, not rerun (owner, 2026-11-26): emeans-cpu random 1M x 4096 seed 0 (vs seed 2) 31.9 vs 29.8 s/pass (+6.8 %); emeans-cpu random 1M x 4096 seed 1 (vs seed 2) 31.6 vs 29.8 s/pass (+5.8 %); faiss-lloyd cohere 1M x 16384 seed 1 main (vs its 25-pass sweep point) 115.1 vs 110.6 s/pass (+4.1 %) | the gap matches day-to-day variation; a rerun would cost hours | per-pass timings vary by 4-7 % between days and machine states; objectives and pass counts are not affected |
| CPU cells ran with 8 of the 10 cores (`BENCH_THREADS=8`), `nice 19`, a systemd memory cap of 12 GiB and swap off | keep the machine usable and stop one cell from taking all RAM during multi-day runs | CPU timings at 10 threads; CPU s/pass would likely be somewhat lower with all cores |
| GPU cells ran with the default 10 host threads; at the small sizes of the defaults section with 8 | the GPU does the work; host threads only feed it | nothing measured here; CPU and GPU thread counts differ, so GPU-vs-CPU ratios are host-specific |
| No heavy runs 23:00-07:00 (owner rule); a watcher stopped each grid at 22:00 after the running cell | quiet hours on a shared personal machine | the CPU grid ran over 2026-11-23 to 2026-11-26, so CPU rows come from different days |
| Load-contaminated cell-seeds were rerun: 6 cell-seeds (cold and warm, 12 records) across 4 cells, dropped and rerun on 2026-11-26 on a quiet machine, the drop logged with the dropped lines kept | concurrent jobs on the machine (development work, an image-model probe, a container that pushed the machine into swap) had inflated their per-pass times | the first, slower timings of those cell-seeds; they are kept locally, not published |
| scikit-learn cohere records (54) were dropped and rerun on 2026-11-24 after a scoring fix | its centroids were off the unit sphere and scored on a different geometry than the other methods | nothing: the replaced records were wrong, not slow |
| The precision study's memory cap was raised from 12 to 16 GiB mid-run (2026-11-26) after 1563 cgroup `memory.max` events; 0 OOM kills, peak 12.07 GiB | the study was being throttled at the cap | precision results are unaffected (deterministic fits); its train times are not used anywhere |
| Precision guidance: option B (owner, 2026-11-23); the random-data spike contradictions of the 0.2.6 records were accepted by the owner on 2026-11-27 (those of the 0.2.5 records on 2026-11-23) | on random data FP16/BF16 drift equals or slightly exceeds the FP32 other-seed drift; the guidance adds a caution instead of a claim | nothing; the contradictions are listed in the Precision section |
| `sklearn-lloyd` on spherical data is Euclidean Lloyd on unit-norm rows with one projection of the final centroids to unit length (scikit-learn has no spherical mode) | scikit-learn is a reference point; `faiss-lloyd` (`spherical=True`, normalised every iteration) is the true spherical Lloyd baseline | how true spherical Lloyd would behave in scikit-learn; read spherical comparisons against `faiss-lloyd` |
| The main grid and the pass sweep were not rerun on emeans-core 0.2.6, faiss-cpu 1.16.1 and emeans-rocm 0.2.16; a spot check of 8 Cohere main cells with one seed replaces the rerun (owner, 2026-12-09) | a full e-means rerun costs many hours of CPU time on a shared personal machine | on the current versions: passes to the same objective, random data at the existing sizes and the spread over seeds; the headline rests on the November 2026 records |
| The Lloyd baselines were not rerun; they ran on faiss-cpu 1.16.0, the spot check on 1.16.1 | cost, and the change under test is the e-means engine | any change of `faiss.Kmeans` between 1.16.0 and 1.16.1 |
| Imports are timed for the CPU methods at the existing sizes only; the import of PyTorch is never timed | the Lloyd baselines were timed with their imports and were not rerun; a GPU method imports PyTorch in the check that it can run, before the clock starts | cold times of the two parts cannot be compared with each other, and a first GPU fit in a new process also waits for PyTorch to load |
| 82 CPU records of the defaults grid were dropped and run again on 2026-12-11: other jobs on the machine had made them about 2.5 times slower | the timings described the load, not the method | the first, slower timings; they are kept locally, not published |
| Revival with `unused_threshold=None` was checked on the CPU only, with one size near one row per centroid | the package does not use it; the owner chose not to measure more sizes (2026-12-12) | how it behaves on the GPU and at other sizes with few rows per centroid |
| No Lloyd baselines at the small sizes (`faiss-lloyd`, `sklearn-lloyd`) | the question is Haystack's defaults up to 0.1.3 against emeans-core's, both e-means; a Lloyd fit has no setting | e-means against Lloyd at 1000 x 32 to 100k x 100 |
| Four small sizes only (1000 x 32, 10000 x 100, 10000 x 1000, 100000 x 100), up to 10 seeds | cost; all are at or below n x k 1e7, where emeans-core's own defaults differ from Haystack's up to 0.1.3 | Nothing was measured between n x k = 1.0e7 and 1.0e8, so the threshold between them is not located by these runs. |
| One fixed data sample per size; the seeds change the fit, not the data | the real 100k set is a fixed subset of the Cohere rows and random data is generated per size | spread over other samples of the same data |
| Passes other than 5 and 20 are not measured at the small sizes (passes seen: 5, 20) | the four settings separate passes, seeding and both; more passes would multiply the cost | other pass counts at these sizes (the pass sweep is a separate section) |
| 20 passes and k-means++ are not measured at the existing sizes | emeans-core uses them only at n x k of 1e7 or less; the existing sizes are all above 1e8 | nothing at the existing sizes: there both default sets run 5 passes with sampled seeding |
| ARI between 0.2.5 and 0.2.6 on 8 settings x 3 seeds only (n = 100k, k = 1024 and 4096, random and Cohere, Triton FP32 and BF16) | the 0.2.5 grid kept no centroids or assignments; a full 0.2.5 rerun with saved centroids would cost about 5 more GPU hours and 6-7 GB | assignment agreement at 1M rows, at k = 16384 and 65536 and on sweep cells; objectives and times are compared on all 62 Triton cells x 3 seeds (186 cell-seed runs per timing) |

## Not run

| data | n | k | kind | passes | method | timing | status | reason | seeds |
|---|---|---|---|---|---|---|---|---|---|
| cohere | 100000 | 16384 | main | - | sklearn-lloyd | warm | skipped | skipped (cost) | 0,1,2 |
| cohere | 100000 | 65536 | main | - | faiss-lloyd | warm | skipped | skipped (cost) | 0,1,2 |
| cohere | 100000 | 65536 | main | - | sklearn-lloyd | warm | skipped | skipped (cost) | 0,1,2 |
| cohere | 1000000 | 4096 | main | - | faiss-lloyd | warm | skipped | skipped (cost) | 0,1,2 |
| cohere | 1000000 | 16384 | main | - | emeans-cpu | warm | skipped | skipped (cost) | 0,1,2 |
| cohere | 1000000 | 16384 | main | - | faiss-lloyd | warm | skipped | skipped (cost) | 0,1,2 |
| cohere | 1000000 | 16384 | sweep | 5 | emeans-cpu | warm | skipped | skipped (cost) | 0,1,2 |
| cohere | 1000000 | 16384 | sweep | 5 | faiss-lloyd | warm | skipped | skipped (cost) | 0,1,2 |
| cohere | 1000000 | 16384 | sweep | 10 | emeans-cpu | warm | skipped | skipped (cost) | 0,1,2 |
| cohere | 1000000 | 16384 | sweep | 10 | faiss-lloyd | warm | skipped | skipped (cost) | 0,1,2 |
| cohere | 1000000 | 16384 | sweep | 25 | emeans-cpu | warm | skipped | skipped (cost) | 0,1,2 |
| cohere | 1000000 | 16384 | sweep | 25 | faiss-lloyd | warm | skipped | skipped (cost) | 0,1,2 |
| cohere | 1000000 | 65536 | main | - | emeans-cpu | warm | skipped | skipped (cost) | 0,1,2 |
| cohere | 1000000 | 65536 | main | - | faiss-lloyd | cold | skipped | not run: est. 3.1 h | 0 |
| cohere | 1000000 | 65536 | main | - | faiss-lloyd | cold | skipped | not run: est. 3.0 h | 1,2 |
| cohere | 1000000 | 65536 | main | - | faiss-lloyd | warm | skipped | not run: est. 3.1 h | 0 |
| cohere | 1000000 | 65536 | main | - | faiss-lloyd | warm | skipped | not run: est. 3.0 h | 1,2 |
| random | 100000 | 16384 | main | - | sklearn-lloyd | warm | skipped | skipped (cost) | 0,1,2 |
| random | 100000 | 65536 | main | - | faiss-lloyd | warm | skipped | skipped (cost) | 0,1,2 |
| random | 100000 | 65536 | main | - | sklearn-lloyd | warm | skipped | skipped (cost) | 0,1,2 |
| random | 1000000 | 4096 | main | - | faiss-lloyd | warm | skipped | skipped (cost) | 0,1,2 |
| random | 1000000 | 16384 | main | - | emeans-cpu | warm | skipped | skipped (cost) | 0,1,2 |
| random | 1000000 | 16384 | main | - | faiss-lloyd | warm | skipped | skipped (cost) | 0,1,2 |
| random | 1000000 | 65536 | main | - | emeans-cpu | warm | skipped | skipped (cost) | 0,1,2 |
| random | 1000000 | 65536 | main | - | faiss-lloyd | cold | skipped | not run: est. 2.9 h | 0 |
| random | 1000000 | 65536 | main | - | faiss-lloyd | cold | skipped | not run: est. 3.0 h | 1 |
| random | 1000000 | 65536 | main | - | faiss-lloyd | cold | skipped | not run: est. 3.2 h | 2 |
| random | 1000000 | 65536 | main | - | faiss-lloyd | warm | skipped | not run: est. 2.9 h | 0 |
| random | 1000000 | 65536 | main | - | faiss-lloyd | warm | skipped | not run: est. 3.0 h | 1 |
| random | 1000000 | 65536 | main | - | faiss-lloyd | warm | skipped | not run: est. 3.2 h | 2 |

## Precision

All fits are deterministic from the same shared start; the reference is FP32. The baselines are an FP32 deterministic rerun and an FP32 run with another seed and another start. FP16 and BF16 run on the emeans-rocm package's Triton rung. Centroids are matched one to one (Hungarian) before measuring. `drift_gap` 1.0 means a centroid moved as far as its nearest other reference centroid; the table shows the median over seeds of the per-run median and the maximum over seeds of the per-run maximum. Labels and objective come from the shared exact FP32 scorer. Runs that fell back to another precision or produced non-finite centroids are left out of the statistics and counted under `excluded`. Cells show `median [min-max]` over seeds.

All 48 records ran on emeans-rocm 0.2.6; the study was not rerun after the engine changes of the speed rerun.

| data | mode | n | k | variant | seeds | drift_gap median | drift_gap max | share same cluster | objective vs FP32 (%) | excluded |
|---|---|---|---|---|---|---|---|---|---|---|
| cohere | euclidean | 100000 | 1024 | fp16 | 3 | 0.436 | 2.51 | 0.56 [0.54-0.592] | -0.0244 [-0.0524--0.0111] | 0 |
| cohere | euclidean | 100000 | 1024 | bf16 | 3 | 0.484 | 2.44 | 0.536 [0.516-0.538] | -0.0181 [-0.0401--0.00366] | 0 |
| cohere | euclidean | 100000 | 1024 | fp32_rerun | 3 | 0 | 0 | 1 [1-1] | 0 [0-0] | 0 |
| cohere | euclidean | 100000 | 1024 | fp32_other_seed | 3 | 0.587 | 2.49 | 0.473 [0.454-0.476] | -0.000242 [-0.0238-0.0279] | 0 |
| cohere | euclidean | 100000 | 4096 | fp16 | 3 | 0.643 | 4.14 | 0.457 [0.452-0.458] | -0.0162 [-0.0404-0.02] | 0 |
| cohere | euclidean | 100000 | 4096 | bf16 | 3 | 0.693 | 3.99 | 0.424 [0.422-0.426] | -0.0104 [-0.0347-0.0552] | 0 |
| cohere | euclidean | 100000 | 4096 | fp32_rerun | 3 | 0 | 0 | 1 [1-1] | 0 [0-0] | 0 |
| cohere | euclidean | 100000 | 4096 | fp32_other_seed | 3 | 0.798 | 4.05 | 0.359 [0.357-0.361] | -0.0572 [-0.104-0.0646] | 0 |
| cohere | euclidean | 1000000 | 1024 | fp16 | 3 | 0.0848 | 2.97 | 0.799 [0.759-0.808] | -0.00655 [-0.00977-0.0174] | 0 |
| cohere | euclidean | 1000000 | 1024 | bf16 | 3 | 0.117 | 3.05 | 0.752 [0.749-0.756] | 0.0118 [0.0109-0.0205] | 0 |
| cohere | euclidean | 1000000 | 1024 | fp32_rerun | 3 | 0 | 0 | 1 [1-1] | 0 [0-0] | 0 |
| cohere | euclidean | 1000000 | 1024 | fp32_other_seed | 3 | 0.315 | 2.37 | 0.581 [0.565-0.592] | 0.00128 [-0.037-0.0129] | 0 |
| cohere | euclidean | 1000000 | 4096 | fp16 | 3 | 0.109 | 2.57 | 0.725 [0.722-0.735] | 0.00632 [-0.0152-0.0109] | 0 |
| cohere | euclidean | 1000000 | 4096 | bf16 | 3 | 0.134 | 2.55 | 0.692 [0.689-0.693] | 0.00253 [-0.0138-0.014] | 0 |
| cohere | euclidean | 1000000 | 4096 | fp32_rerun | 3 | 0 | 0 | 1 [1-1] | 0 [0-0] | 0 |
| cohere | euclidean | 1000000 | 4096 | fp32_other_seed | 3 | 0.424 | 2.7 | 0.532 [0.531-0.535] | 0.00874 [-0.0353-0.0334] | 0 |
| cohere | spherical | 100000 | 1024 | fp16 | 3 | 0.495 | 2.34 | 0.522 [0.519-0.524] | -0.0661 [-0.0696--0.0513] | 0 |
| cohere | spherical | 100000 | 1024 | bf16 | 3 | 0.538 | 2.4 | 0.5 [0.491-0.505] | -0.0178 [-0.0302--0.00855] | 0 |
| cohere | spherical | 100000 | 1024 | fp32_rerun | 3 | 0 | 0 | 1 [1-1] | 0 [0-0] | 0 |
| cohere | spherical | 100000 | 1024 | fp32_other_seed | 3 | 0.604 | 2.85 | 0.465 [0.447-0.466] | -0.00653 [-0.026-0.00459] | 0 |
| cohere | spherical | 100000 | 4096 | fp16 | 3 | 0.683 | 5.62 | 0.431 [0.427-0.435] | -0.00462 [-0.0387-0.0482] | 0 |
| cohere | spherical | 100000 | 4096 | bf16 | 3 | 0.722 | 7.88 | 0.409 [0.408-0.412] | -0.000267 [-0.0333-0.0306] | 0 |
| cohere | spherical | 100000 | 4096 | fp32_rerun | 3 | 0 | 0 | 1 [1-1] | 0 [0-0] | 0 |
| cohere | spherical | 100000 | 4096 | fp32_other_seed | 3 | 0.803 | 7.35 | 0.359 [0.358-0.36] | -0.0157 [-0.128-0.0773] | 0 |
| cohere | spherical | 1000000 | 1024 | fp16 | 3 | 0.109 | 2.13 | 0.758 [0.733-0.769] | 0.00801 [0.00792-0.0122] | 0 |
| cohere | spherical | 1000000 | 1024 | bf16 | 3 | 0.145 | 2.08 | 0.717 [0.709-0.734] | 0.0138 [-0.0273-0.0457] | 0 |
| cohere | spherical | 1000000 | 1024 | fp32_rerun | 3 | 0 | 0 | 1 [1-1] | 0 [0-0] | 0 |
| cohere | spherical | 1000000 | 1024 | fp32_other_seed | 3 | 0.341 | 2.4 | 0.579 [0.575-0.584] | -0.00642 [-0.013-0.00491] | 0 |
| cohere | spherical | 1000000 | 4096 | fp16 | 3 | 0.138 | 2.33 | 0.689 [0.683-0.691] | 0.00139 [-0.000839-0.0206] | 0 |
| cohere | spherical | 1000000 | 4096 | bf16 | 3 | 0.169 | 2.59 | 0.664 [0.653-0.665] | 0.00188 [-0.0214-0.0034] | 0 |
| cohere | spherical | 1000000 | 4096 | fp32_rerun | 3 | 0 | 0 | 1 [1-1] | 0 [0-0] | 0 |
| cohere | spherical | 1000000 | 4096 | fp32_other_seed | 3 | 0.411 | 2.58 | 0.538 [0.538-0.539] | -0.0148 [-0.0302-0.0235] | 0 |
| random | euclidean | 100000 | 1024 | fp16 | 3 | 1.17 | 2.65 | 0.0104 [0.01-0.0107] | 0.0186 [0.00491-0.0352] | 0 |
| random | euclidean | 100000 | 1024 | bf16 | 3 | 1.17 | 2.7 | 0.0106 [0.0102-0.0106] | 0.00736 [-0.0228-0.00996] | 0 |
| random | euclidean | 100000 | 1024 | fp32_rerun | 3 | 0 | 0 | 1 [1-1] | 0 [0-0] | 0 |
| random | euclidean | 100000 | 1024 | fp32_other_seed | 3 | 1.18 | 2.6 | 0.0105 [0.0104-0.0106] | -0.00726 [-0.0179-0.016] | 0 |
| random | euclidean | 100000 | 4096 | fp16 | 3 | 1.21 | 4.53 | 0.0341 [0.034-0.0352] | -0.0168 [-0.034--0.00513] | 0 |
| random | euclidean | 100000 | 4096 | bf16 | 3 | 1.22 | 3.67 | 0.0348 [0.0341-0.0356] | -0.0162 [-0.0245--0.00423] | 0 |
| random | euclidean | 100000 | 4096 | fp32_rerun | 3 | 0 | 0 | 1 [1-1] | 0 [0-0] | 0 |
| random | euclidean | 100000 | 4096 | fp32_other_seed | 3 | 1.21 | 4.15 | 0.0323 [0.0321-0.0328] | -0.0873 [-0.131-0.07] | 0 |
| random | euclidean | 1000000 | 1024 | fp16 | 3 | 1 | 1.67 | 0.00377 [0.00376-0.00382] | 0.000456 [0.000301-0.00131] | 0 |
| random | euclidean | 1000000 | 1024 | bf16 | 3 | 1 | 1.64 | 0.00385 [0.00378-0.00389] | 7.82e-05 [-9.49e-05-0.00177] | 0 |
| random | euclidean | 1000000 | 1024 | fp32_rerun | 3 | 0 | 0 | 1 [1-1] | 0 [0-0] | 0 |
| random | euclidean | 1000000 | 1024 | fp32_other_seed | 3 | 1 | 1.63 | 0.00382 [0.0038-0.0039] | 0.000203 [-0.00114-0.00118] | 0 |
| random | euclidean | 1000000 | 4096 | fp16 | 3 | 1.13 | 2.36 | 0.00236 [0.00235-0.00244] | 0.00428 [0.000128-0.00622] | 0 |
| random | euclidean | 1000000 | 4096 | bf16 | 3 | 1.13 | 2.52 | 0.00236 [0.00233-0.00241] | 0.00114 [-0.00436-0.0012] | 0 |
| random | euclidean | 1000000 | 4096 | fp32_rerun | 3 | 0 | 0 | 1 [1-1] | 0 [0-0] | 0 |
| random | euclidean | 1000000 | 4096 | fp32_other_seed | 3 | 1.13 | 2.45 | 0.00232 [0.00229-0.00236] | -0.00189 [-0.00226-0.000384] | 0 |
| random | spherical | 100000 | 1024 | fp16 | 3 | 0.996 | 1.04 | 0.0114 [0.0109-0.0117] | 0.00105 [-0.000542-0.00417] | 0 |
| random | spherical | 100000 | 1024 | bf16 | 3 | 0.996 | 1.05 | 0.0115 [0.0112-0.0119] | 0.00348 [0.00308-0.0076] | 0 |
| random | spherical | 100000 | 1024 | fp32_rerun | 3 | 0 | 0 | 1 [1-1] | 0 [0-0] | 0 |
| random | spherical | 100000 | 1024 | fp32_other_seed | 3 | 0.997 | 1.05 | 0.0114 [0.0111-0.0117] | -0.00363 [-0.00471-0.00333] | 0 |
| random | spherical | 100000 | 4096 | fp16 | 3 | 0.99 | 1.04 | 0.0394 [0.0391-0.0394] | -0.00717 [-0.00936-0.00512] | 0 |
| random | spherical | 100000 | 4096 | bf16 | 3 | 0.99 | 1.04 | 0.0382 [0.0381-0.0387] | 0.00219 [-0.00481-0.00227] | 0 |
| random | spherical | 100000 | 4096 | fp32_rerun | 3 | 0 | 0 | 1 [1-1] | 0 [0-0] | 0 |
| random | spherical | 100000 | 4096 | fp32_other_seed | 3 | 0.99 | 1.04 | 0.0376 [0.0369-0.0381] | -0.000335 [-0.00215-0.00447] | 0 |
| random | spherical | 1000000 | 1024 | fp16 | 3 | 0.997 | 1.04 | 0.00383 [0.00371-0.00383] | 0.00318 [-0.000483-0.00528] | 0 |
| random | spherical | 1000000 | 1024 | bf16 | 3 | 0.998 | 1.04 | 0.00382 [0.0038-0.00383] | 0.00184 [-0.000211-0.00344] | 0 |
| random | spherical | 1000000 | 1024 | fp32_rerun | 3 | 0 | 0 | 1 [1-1] | 0 [0-0] | 0 |
| random | spherical | 1000000 | 1024 | fp32_other_seed | 3 | 0.997 | 1.03 | 0.00378 [0.0037-0.00384] | 0.000129 [-0.00232-0.0054] | 0 |
| random | spherical | 1000000 | 4096 | fp16 | 3 | 1 | 1.04 | 0.00244 [0.00242-0.00257] | 0.00191 [0.00127-0.00253] | 0 |
| random | spherical | 1000000 | 4096 | bf16 | 3 | 1 | 1.04 | 0.00249 [0.00249-0.00258] | -0.000397 [-0.00101-0.00347] | 0 |
| random | spherical | 1000000 | 4096 | fp32_rerun | 3 | 0 | 0 | 1 [1-1] | 0 [0-0] | 0 |
| random | spherical | 1000000 | 4096 | fp32_other_seed | 3 | 1 | 1.04 | 0.00244 [0.0024-0.00251] | -0.00107 [-0.00144-0.00168] | 0 |

### Storage floor

FP32 reference centroids rounded to FP16 or BF16 and back: the least drift possible.

| data | mode | n | k | variant | seeds | drift_gap median | drift_gap max | share same cluster | objective vs FP32 (%) | excluded |
|---|---|---|---|---|---|---|---|---|---|---|
| cohere | euclidean | 100000 | 1024 | round16 | 3 | 0.000863 | 0.00159 | 1 [1-1] | 1.83e-05 [1.78e-05-2.1e-05] | 0 |
| cohere | euclidean | 100000 | 1024 | roundbf | 3 | 0.00691 | 0.0134 | 1 [1-1] | 0.000991 [0.000956-0.000994] | 0 |
| cohere | euclidean | 100000 | 4096 | round16 | 3 | 0.000724 | 0.0027 | 1 [1-1] | 2.04e-05 [2.02e-05-2.21e-05] | 0 |
| cohere | euclidean | 100000 | 4096 | roundbf | 3 | 0.00578 | 0.0185 | 1 [1-1] | 0.00114 [0.00113-0.00115] | 0 |
| cohere | euclidean | 1000000 | 1024 | round16 | 3 | 0.00089 | 0.0021 | 1 [1-1] | 1.85e-05 [1.63e-05-1.9e-05] | 0 |
| cohere | euclidean | 1000000 | 1024 | roundbf | 3 | 0.00717 | 0.0141 | 0.999 [0.999-0.999] | 0.000962 [0.000935-0.000963] | 0 |
| cohere | euclidean | 1000000 | 4096 | round16 | 3 | 0.000784 | 0.0019 | 1 [1-1] | 1.99e-05 [1.89e-05-2.03e-05] | 0 |
| cohere | euclidean | 1000000 | 4096 | roundbf | 3 | 0.00629 | 0.0145 | 1 [1-1] | 0.00108 [0.00108-0.00109] | 0 |
| cohere | spherical | 100000 | 1024 | round16 | 3 | 0.000805 | 0.00158 | 1 [1-1] | 0.000143 [-0.000294-0.000248] | 0 |
| cohere | spherical | 100000 | 1024 | roundbf | 3 | 0.00648 | 0.013 | 1 [0.999-1] | 0.000931 [0.000769-0.00152] | 0 |
| cohere | spherical | 100000 | 4096 | round16 | 3 | 0.000681 | 0.00458 | 1 [1-1] | -0.000151 [-0.000186-8.22e-05] | 0 |
| cohere | spherical | 100000 | 4096 | roundbf | 3 | 0.00545 | 0.0352 | 1 [1-1] | 0.00106 [0.001-0.00113] | 0 |
| cohere | spherical | 1000000 | 1024 | round16 | 3 | 0.000831 | 0.00157 | 1 [1-1] | -0.000243 [-0.000298--1.44e-05] | 0 |
| cohere | spherical | 1000000 | 1024 | roundbf | 3 | 0.00664 | 0.0119 | 0.998 [0.998-0.998] | 0.000891 [6.49e-05-0.0036] | 0 |
| cohere | spherical | 1000000 | 4096 | round16 | 3 | 0.000736 | 0.00188 | 1 [1-1] | 5.52e-05 [3.01e-05-0.000139] | 0 |
| cohere | spherical | 1000000 | 4096 | roundbf | 3 | 0.00586 | 0.0138 | 0.999 [0.999-0.999] | 0.0011 [0.000396-0.00154] | 0 |
| random | euclidean | 100000 | 1024 | round16 | 3 | 0.000185 | 0.000245 | 1 [1-1] | -2.3e-09 [-1.06e-07-9.04e-08] | 0 |
| random | euclidean | 100000 | 1024 | roundbf | 3 | 0.00149 | 0.00198 | 1 [1-1] | 8.79e-06 [8.11e-06-9.46e-06] | 0 |
| random | euclidean | 100000 | 4096 | round16 | 3 | 0.000197 | 0.000534 | 1 [1-1] | -1.12e-07 [-1.52e-07--8.02e-08] | 0 |
| random | euclidean | 100000 | 4096 | roundbf | 3 | 0.00158 | 0.00405 | 1 [1-1] | 2.08e-05 [2.04e-05-2.09e-05] | 0 |
| random | euclidean | 1000000 | 1024 | round16 | 3 | 0.000157 | 0.000259 | 1 [1-1] | -1.18e-07 [-1.92e-07--5.13e-08] | 0 |
| random | euclidean | 1000000 | 1024 | roundbf | 3 | 0.00125 | 0.00198 | 0.999 [0.999-0.999] | 3.19e-06 [2.51e-06-4.1e-06] | 0 |
| random | euclidean | 1000000 | 4096 | round16 | 3 | 0.000179 | 0.000281 | 1 [1-1] | -1.07e-07 [-1.16e-07--6.67e-09] | 0 |
| random | euclidean | 1000000 | 4096 | roundbf | 3 | 0.00143 | 0.00231 | 1 [1-1] | 6.94e-06 [6.59e-06-7.16e-06] | 0 |
| random | spherical | 100000 | 1024 | round16 | 3 | 0.000156 | 0.000174 | 1 [1-1] | 4.4e-05 [1.49e-05-9.67e-05] | 0 |
| random | spherical | 100000 | 1024 | roundbf | 3 | 0.00125 | 0.00138 | 1 [1-1] | 8.42e-05 [-0.000182-0.000266] | 0 |
| random | spherical | 100000 | 4096 | round16 | 3 | 0.000157 | 0.000177 | 1 [1-1] | -3.55e-05 [-4.49e-05--6.08e-06] | 0 |
| random | spherical | 100000 | 4096 | roundbf | 3 | 0.00126 | 0.00142 | 1 [1-1] | 2.34e-06 [-6.65e-05-0.000181] | 0 |
| random | spherical | 1000000 | 1024 | round16 | 3 | 0.000156 | 0.000174 | 1 [1-1] | -7.52e-06 [-5.06e-05-0.000121] | 0 |
| random | spherical | 1000000 | 1024 | roundbf | 3 | 0.00125 | 0.00138 | 0.999 [0.999-0.999] | -0.00025 [-0.000396--0.000158] | 0 |
| random | spherical | 1000000 | 4096 | round16 | 3 | 0.000157 | 0.000176 | 1 [1-1] | -1.68e-05 [-1.81e-05-2.01e-05] | 0 |
| random | spherical | 1000000 | 4096 | roundbf | 3 | 0.00126 | 0.00144 | 1 [1-1] | 5.66e-06 [-0.000117-0.00019] | 0 |

### Reduced precision against reseeding

Ratio: FP16 or BF16 drift_gap median over the FP32 other-seed drift_gap median (1.00: reduced precision moves the centroids as much as a new seed does). Share: median share of documents in the same cluster as under the FP32 reference.

| data | mode | n | k | FP16 / reseed | BF16 / reseed | share FP16 | share BF16 | share reseed |
|---|---|---|---|---|---|---|---|---|
| cohere | euclidean | 100k | 1024 | 0.74 | 0.82 | 0.56 | 0.536 | 0.473 |
| cohere | euclidean | 100k | 4096 | 0.81 | 0.87 | 0.457 | 0.424 | 0.359 |
| cohere | euclidean | 1M | 1024 | 0.27 | 0.37 | 0.799 | 0.752 | 0.581 |
| cohere | euclidean | 1M | 4096 | 0.26 | 0.32 | 0.725 | 0.692 | 0.532 |
| cohere | spherical | 100k | 1024 | 0.82 | 0.89 | 0.522 | 0.5 | 0.465 |
| cohere | spherical | 100k | 4096 | 0.85 | 0.90 | 0.431 | 0.409 | 0.359 |
| cohere | spherical | 1M | 1024 | 0.32 | 0.43 | 0.758 | 0.717 | 0.579 |
| cohere | spherical | 1M | 4096 | 0.34 | 0.41 | 0.689 | 0.664 | 0.538 |
| random | euclidean | 100k | 1024 | 1.00 | 1.00 | 0.0104 | 0.0106 | 0.0105 |
| random | euclidean | 100k | 4096 | 1.01 | 1.01 | 0.0341 | 0.0348 | 0.0323 |
| random | euclidean | 1M | 1024 | 1.00 | 1.00 | 0.00377 | 0.00385 | 0.00382 |
| random | euclidean | 1M | 4096 | 1.00 | 1.00 | 0.00236 | 0.00236 | 0.00232 |
| random | spherical | 100k | 1024 | 1.00 | 1.00 | 0.0114 | 0.0115 | 0.0114 |
| random | spherical | 100k | 4096 | 1.00 | 1.00 | 0.0394 | 0.0382 | 0.0376 |
| random | spherical | 1M | 1024 | 1.00 | 1.00 | 0.00383 | 0.00382 | 0.00378 |
| random | spherical | 1M | 4096 | 1.00 | 1.00 | 0.00244 | 0.00249 | 0.00244 |

- cohere: ratio 0.26-0.90.
- random: ratio 1.00-1.01.
- Real data: FP16/BF16 objective vs FP32 between -0.070 % and +0.055 % over seeds.

Use FP32 when stable `cluster_id`s matter: at about 100k rows, FP16 and BF16 change document assignments almost as much as reseeding does (owner decision, option B, 2026-11-23).

Spike check: results contradict the Phase 2 spike; reported as measured, guidance not changed:

- random euclidean n=100000 k=4096: fp16 drift_gap median 1.21 is not below the FP32 other-seed baseline 1.21
- random euclidean n=100000 k=4096: bf16 drift_gap median 1.22 is not below the FP32 other-seed baseline 1.21
- random euclidean n=1000000 k=1024: bf16 drift_gap median 1 is not below the FP32 other-seed baseline 1
- random euclidean n=1000000 k=4096: bf16 drift_gap median 1.13 is not below the FP32 other-seed baseline 1.13
- random spherical n=1000000 k=1024: fp16 drift_gap median 0.997 is not below the FP32 other-seed baseline 0.997
- random spherical n=1000000 k=1024: bf16 drift_gap median 0.998 is not below the FP32 other-seed baseline 0.997

Each contradiction is a reduced-precision drift equal to or slightly above the FP32 other-seed drift (random euclidean 100k x 4096: fp16 1.214, bf16 1.216 vs 1.206; random euclidean 1M x 1024: bf16 1.001 vs 1.000; random euclidean 1M x 4096: bf16 1.128 vs 1.127; random spherical 1M x 1024: fp16 0.997, bf16 0.998 vs 0.997). These 6 contradictions of the 0.2.6 records were accepted by the owner on 2026-11-27 (those of the 0.2.5 records on 2026-11-23), who kept option B: the caution above, no other change to the precision guidance.
