# Benchmarks

Scripts that compare e-means with Lloyd's k-means on random and real 768-d vectors. Everything runs
through `hatch run`, from this `benchmarks/` folder. Nothing here is published or installed as a package.

## What this compares

| Method | What it is | Env |
|---|---|---|
| `emeans-gpu-triton-fp32`, `emeans-gpu-triton-bf16` | e-means on GPU through emeans-rocm 0.2.16 (PyPI) (Triton kernels, FP32 and BF16); the precision study ran on 0.2.6 | `bench-gpu-fork` |
| `emeans-gpu-native-fp32` | e-means on GPU through stock upstream e-means (native FP32 rung) | `bench-gpu` |
| `emeans-cpu` | e-means on CPU through emeans-core 0.2.6 | `bench-cpu` |
| `faiss-lloyd` | `faiss.Kmeans`, Lloyd's k-means baseline | `bench-cpu` |
| `sklearn-lloyd` | scikit-learn `KMeans(algorithm="lloyd")`, Lloyd's k-means baseline | `bench-cpu` |

e-means is a mini-batch k-means. Lloyd's k-means, the classic algorithm, appears only as the baseline.

## Protocol

The same protocol is printed at the top of `RESULTS.md`.

- In the main grid every method in a cell starts from the same seeded sample of k data rows (for e-means this goes
  through emeans-core's private `_init_centroids` argument). In the defaults grid (below) no start is passed: each
  setting seeds itself.
- Passes are stated per method: e-means 5 passes, `faiss.Kmeans` `niter=25`, scikit-learn `max_iter=300`,
  `tol=1e-4`, `n_init=1`. `faiss.Kmeans` can stop early, so the pass check accepts `0 < used <= niter` and the
  record keeps the passes actually used. A pass sweep (1, 2, 5, 10, 25) runs on three cells.
- No silent subsampling (faiss `max_points_per_centroid` is raised so it never subsamples).
- The final objective is computed by one shared exact scorer (CPU, FP32 distances, float64 accumulation) for
  every method.
- Cold time is the first run in a fresh process. Warm time is a repeat in the same process (skipped for CPU
  cells estimated over 5 minutes). Host-to-GPU transfer is timed separately. In the main
  grid the CPU methods, Lloyd included, are timed with their imports. The GPU methods import PyTorch before the clock
  starts, in both grids, so GPU cold times do not include it. In the defaults grid no import is timed. `seconds` excludes the host-to-GPU
  copy (`transfer_s`) and the final labelling (`assign_seconds`); `train_seconds` excludes the k-means++ seeding,
  so it is shown only as training time without seeding.
- At least 3 seeds (0, 1, 2).
- Grid: k = 1024, 4096, 16384, 65536 at n = 100k and 1M, on random Euclidean data and on real spherical data.
- Real data is the Cohere Wikipedia embeddings. The file is not unit-norm, so the loader normalises each row.
- Spherical baselines: `faiss-lloyd` (`faiss.Kmeans(spherical=True)`) normalises its centroids to unit length
  after every iteration, so it is the true spherical Lloyd baseline; read spherical comparisons against it.
  scikit-learn has no spherical mode: `sklearn-lloyd` runs Euclidean Lloyd on the unit-norm rows, then projects
  its final centroids to unit length once, after training. It is scored on the sphere like the others, but it is
  not spherical Lloyd (no projection per iteration).
  The real 100k set is a seeded, sorted random subset of the 1M rows: seed 20261105 (`COHERE_SUBSET_SEED` in
  `data.py`), row-index sha256 `19fd6db7de0e1f3c90a6bf0a4ad6e370a4a92fe07bbaa17b590018286ca6ac72`. The Triton records (rerun on emeans-rocm 0.2.6) and the
  precision study records carry `subset_seed`, `subset_rows_sha256` and the raw norm range per record; the other
  methods' published records predate these fields. RESULTS.md gives the counts.
- Each cell has a per-seed time cap (default 60 minutes). A cell whose estimate is over the cap is reported as
  `not run: est. X h`, never dropped.

## Setup

Three hatch envs, all local. The two GPU envs are AMD ROCm only and are never built in CI.

| Env | Use |
|---|---|
| `bench-cpu` | CPU methods, data fetch, report, ARI script, lint, types (pins `emeans-core==0.2.6`, `faiss-cpu==1.16.1`) |
| `bench-gpu` | stock upstream e-means on GPU (`torch` ROCm build pinned in `pyproject.toml`, installed from the AMD index) |
| `bench-gpu-fork` | `emeans-rocm==0.2.16` (PyPI) on GPU for speed; the precision study (`results/precision.jsonl`) was made with 0.2.6 |

The envs install emeans-haystack 0.2.0 from PyPI, the version the figures belong to, not the package in this repository:
later versions need a newer emeans-core than the pinned 0.2.6. The first run of each env builds it. `hatch env prune`
removes all of them, the GPU envs included, and is rarely what you want.

`bench-gpu-fork` installs `emeans-core[rocm]`, with emeans-rocm locked by `emeans-rocm==0.2.16` (PyPI), on top of
the ROCm torch of `bench-gpu`, and its records
store `versions.emeans_source` as `"emeans-rocm 0.2.16"` (the stock envs store a `faiss-cpu` label; the older
archives say `"emeans-rocm 0.2.6"`, `"e-means-rocm"` or `"faiss-cpu"`). The e-means records carry
`versions.emeans_core` (0.2.6), and `defaults_ari.py` refuses records of any other version. Reproducing the
precision study needs `emeans-rocm==0.2.6`.

```bash
cd benchmarks
export BENCH_HOST_LABEL="my-host"                          # free-text label stored in the records
export BENCH_THREADS=10                                    # optional, CPU threads (default 10)
```

Set `EMEANS_ROCM_GFX` if your card is not `gfx1200`.

## Data

```bash
hatch run bench-cpu:run fetch_data.py
hatch run bench-cpu:run fetch_data.py --verify-only
```

The first command downloads the Cohere file (about 3 GB, pinned dataset revision and sha256) into `cache/`.
`--verify-only` checks the file already on disk. `cache/` is gitignored.

## Smoke

A tiny grid (10k x 256, one seed, a couple of passes) that proves every method runs in its env on both data
types. Smoke output goes to `scratch/smoke/` and never to `results/`.

```bash
rm -rf scratch/smoke
hatch run bench-cpu:run run_grid.py --smoke --data random cohere
hatch run bench-gpu:run run_grid.py --smoke --data random cohere
hatch run bench-gpu-fork:run run_grid.py --smoke --data random cohere
hatch run bench-gpu-fork:run precision.py --smoke
hatch run bench-cpu:run report.py --smoke
```

Each env skips the methods it cannot run and says so. `scratch/smoke/RESULTS.md` should list all six methods.
Run the tests too: `hatch run bench-cpu:test`, `hatch run bench-gpu:test`, `hatch run bench-gpu-fork:test`.

## Full run

Run one env at a time, never concurrently: CPU and GPU runs would disturb each other's timings and can
exhaust host RAM. Every run appends to `results/speed.jsonl`. The 744 e-means records of the earlier engines were moved to
`results/speed-emeans-rocm-0.2.6.jsonl` (Triton) and `results/speed-pre-emeans-core.jsonl` (CPU and native GPU).
They are still the source of the main tables and the pass sweep of `RESULTS.md`. `results/speed.jsonl` holds the Lloyd
records and the spot check on current versions (8 Cohere main cells per e-means method, seed 0). Order of a full run:

```bash
hatch run bench-gpu-fork:run run_grid.py --methods emeans-gpu-triton-fp32 emeans-gpu-triton-bf16
hatch run bench-gpu:run run_grid.py --methods emeans-gpu-native-fp32
hatch run bench-cpu:run run_grid.py --methods emeans-cpu faiss-lloyd sklearn-lloyd   # the long one
```

To keep the desktop usable during the long CPU run, give it fewer threads, the lowest priority and a memory
ceiling. A cell that hits the ceiling is killed on its own and recorded as failed, instead of the whole system
swapping:

```bash
BENCH_THREADS=8 systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0 \
  nice -n 19 hatch run bench-cpu:run run_grid.py --methods emeans-cpu faiss-lloyd sklearn-lloyd
```

The published CPU runs used this 12 GiB cap (peak 7.5 GiB, at k = 65536). The precision study ran under the same
12 GiB cap and was raised to 16 GiB mid-run after it was throttled at the cap (peak 12.07 GiB, no OOM kill); give
the precision study 16 GiB (`-p MemoryMax=16G`).

Every CPU method gets the same thread count, and each record stores it (`host.omp_threads`). Keep other heavy work
off the machine while it runs, or the timings suffer. A failed or timed-out cell counts as done on resume: delete
its lines from `results/speed.jsonl` to run it again.

Always pass `--methods`: without it each env runs every method it can, so the GPU envs would also run the CPU
methods, and those rows would come from the wrong env.

The defaults grid (below) is run the same way, one env at a time, with `--defaults`.

The runs are resumable. Interrupt one (Ctrl-C) and run the same command again; finished cells are skipped.
Each cell runs in its own fresh process with a hard timeout.

Options:

- `--cap-min 60` per-seed time cap in minutes (default 60); `--no-cap` measures the expensive Lloyd cells in full.
- `--timeout-min M` hard limit per worker process.
- `--methods ...`, `--data random cohere`, `--seeds 0 1 2`, `--kind main|sweep|all`, `--results PATH`.
- `--defaults` runs the defaults grid instead (below); `--sizes 1000x32 10000x100` and `--settings haystack core`
  narrow it; `--seeds` defaults to 0 to 9 there.
- `--window HH:MM-HH:MM` starts a new cell only inside that local-time window; when it closes the run stops after
  the cell in progress and exits with 4. Run the same command again the next day.
- `--status` runs nothing: it lists the expected, finished and missing cells and the failed ones, and exits 1 when
  something is missing or a file has a torn line.

Cells in the full grid: `bench-gpu-fork` 186 (96 main, 90 sweep), `bench-gpu` 93 (48 main, 45 sweep),
`bench-cpu` 240 (120 main, 120 sweep). scikit-learn runs at 100k only: faiss is the Lloyd baseline at every
size, and scikit-learn at 1M would take most of the CPU time for little extra information. The 1M-row faiss cells
dominate the time.

Estimates from one probe on a 10-core CPU and an RX 9060 XT (they will vary; the run measures them):

| n x k | n | k | faiss per iteration | faiss 25 iterations | e-means CPU 5 passes |
|---|---|---|---|---|---|
| 1.0e8 | 100k | 1024 | 0.6 s | 16 s | 3 s |
| 4.1e8 | 100k | 4096 | 2.6 s | 1.1 min | 13 s |
| 1.6e9 | 100k | 16384 | 10 s | 4.3 min | 52 s |
| 6.5e9 | 100k | 65536 | 42 s | 18 min | 3.5 min |
| 1.0e9 | 1M | 1024 | 6.4 s | 2.7 min | 32 s |
| 4.1e9 | 1M | 4096 | 26 s | 11 min | 2.2 min |
| 1.6e10 | 1M | 16384 | 105 s | 44 min | 8.8 min |
| 6.5e10 | 1M | 65536 | 7 min | 2.9 h | 35 min |

The whole speed grid is on the order of 30 to 40 hours of serial CPU time; GPU envs take minutes to about an
hour each.

## Defaults grid

The defaults of `emeans-haystack` up to 0.1.3 against emeans-core's. `run_grid.py --defaults` runs the four e-means
methods at four small sizes (1000 x 32, 10000 x 100, 10000 x 1000, 100000 x 100) on random and Cohere data, 10 seeds,
with four settings (`--settings`, from `methods.SETTINGS`), and writes `results/defaults.jsonl`:

| Setting | Passes | Seeding |
|---|---|---|
| `haystack` | 5 | sample rows |
| `p20-sample` | 20 | sample rows |
| `p5-kpp` | 5 | k-means++ |
| `core` | emeans-core's own (`nepochs=None`, `init="auto"`): 20 passes and k-means++ when n x k is at most 1e7, else 5 and sample | |

`haystack` holds the defaults up to 0.1.3: 5 passes, and a GPU only from n x k = 1e10. Since 0.2.0 the default is
`nepochs=None`, sampled rows and a GPU from n x k = 1e7; at these four sizes its passes and seeding are those of
`p20-sample`.

No shared start is passed, so each setting seeds itself; the record keeps `setting`, `init_used`, `passes_used`,
`train_seconds` and `assign_seconds`. The scorer saves each fit's labels as `scratch/labels/<cell key>.npy` (for the
main grid too), which `defaults_ari.py` reads. The Lloyd baselines are not run at these sizes.

```bash
BENCH_THREADS=8 systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0 \
  nice -n 19 hatch run bench-cpu:run run_grid.py --defaults --methods emeans-cpu
hatch run bench-gpu-fork:run run_grid.py --defaults --methods emeans-gpu-triton-fp32 emeans-gpu-triton-bf16
hatch run bench-gpu:run run_grid.py --defaults --methods emeans-gpu-native-fp32
hatch run bench-cpu:run run_grid.py --defaults --status        # what is missing
```

The existing main grid was not rerun in full on emeans-core 0.2.6, faiss-cpu 1.16.1 and emeans-rocm 0.2.16. The spot
check covers the 8 Cohere main cells with seed 0: the commands of "Full run" with `--data cohere --seeds 0 --kind main`.

### ARI between settings

```bash
hatch run bench-cpu:run defaults_ari.py --main-data cohere --main-seeds 0 --require-all
```

`defaults_ari.py` reads `results/defaults.jsonl`, `results/speed.jsonl` and `scratch/labels/` (`--defaults`,
`--speed`, `--labels` change them) and writes `results/defaults-ari.jsonl` (`--out`): one line per comparison
(`setting`, `device`, `default-sets` and `seeds`), each with the median, minimum and maximum ARI and a `sources`
digest of the records it used. In `seeds` lines the `seeds` field holds `[a, b]` pairs; in the other lines it holds
the seed list. It exits 2 for a record of another emeans-core or emeans-rocm version, a missing or unreadable label
file, or no record. `--main-data` and `--main-seeds` say which part of the main grid was run (here the spot check;
default: all of it); with one seed there is no `seeds` line for it. A method that lacks a record in any cell of its grid is left out and listed; with
`--require-all` the file is still written and the script then exits 2.

## Precision study

FP16 and BF16 against an FP32 reference, plus an FP32 rerun and an FP32 other-seed baseline, at k = 1024 and
4096, n = 100k and 1M, both modes, random and real data, 3 seeds (48 cells). It needs
bench-gpu-fork (emeans-rocm installed) and is resumable:

```bash
hatch run bench-gpu-fork:run precision.py
```

Records go to `results/precision.jsonl`.

## Report

```bash
hatch run bench-cpu:run report.py --check
hatch run bench-cpu:run report.py \
  --prev-speed results/speed-emeans-rocm-0.2.5.jsonl \
  --prev-precision results/precision-emeans-rocm-0.2.5.jsonl \
  --version-ari results/version-ari-emeans-rocm-0.2.5-0.2.6.jsonl \
  --version-speed results/speed-emeans-rocm-0.2.6.jsonl
```

`--check` lists problems: missing cells, fewer than 3 seeds, failed or timed-out cells, results that contradict the
earlier precision spike, missing defaults records or defaults cells with fewer than 10 seeds, and a
`defaults-ari.jsonl` that is absent, has no `sources` or was computed from other records than the current ones
(the digest is compared, never file dates). It exits 1 when it lists anything, so it exits 1 for the 6 accepted spike
contradictions of the precision study. `report.py` writes `RESULTS.md` from the two archives above and the Lloyd
records (main tables and pass sweep), the e-means records of `results/speed.jsonl` (section "Spot check on current
versions"), `results/precision.jsonl` and, when they exist, `results/defaults.jsonl` and
`results/defaults-ari.jsonl` (`--defaults` and `--defaults-ari` give other paths), which adds the section
"Defaults: Haystack vs emeans-core". With the four version flags the page also carries the version comparison; give
all four or none. `--published FILE...` gives other files than the two archives; with `--results` or `--smoke` and no
`--published`, the page is made from that one file. `--smoke` reads and writes under `scratch/smoke/`.

Local only: `report.py` can add a comparison of the Triton records with those of the earlier fork build, which were
replaced by the `emeans-rocm` 0.2.5 rerun (itself replaced by the 0.2.6 rerun) and are not committed. The published `RESULTS.md` leaves it out, because
its source records are not published. On the owner's machine all 192 precision drift_gap medians of the two builds
were bit-identical. To render it into a local page, pass the dropped records and a scratch output:

```bash
hatch run bench-cpu:run report.py --out scratch/RESULTS-with-fork.md \
  --fork-speed scratch/dropped-fork-gpu-speed-20261126T112236.jsonl \
  --fork-precision scratch/dropped-fork-gpu-precision-20261126T112236.jsonl
```

### Version comparison

`RESULTS.md` compares emeans-rocm 0.2.5 with 0.2.6 on the Triton cells.

- The 0.2.5 Triton and precision records were moved out of `results/speed.jsonl` and `results/precision.jsonl` into
  `results/speed-emeans-rocm-0.2.5.jsonl` and `results/precision-emeans-rocm-0.2.5.jsonl` by
  `scratch/drop_025_triton.py` (logged) before the 0.2.6 run wrote the main files.
- The 0.2.5 grid kept no centroids. Centroids of both versions were captured on the 100k subset (8 settings, seeds
  0-2) with `scratch/capture_versions.sh <dir> <seeds>`: run it in `bench-gpu-fork` with the version installed,
  outside quiet hours.
- `hatch run bench-cpu:run compare_versions.py` scores them: a setting passes when the 0.2.6 median objective lies
  inside the min-max of the 0.2.5 objectives and the median ARI between versions is at least the median ARI between
  0.2.5 seeds; any failing setting exits 3 and needs an owner decision. The result is in
  `results/version-ari-emeans-rocm-0.2.5-0.2.6.jsonl`.
- `report.py` renders the comparison when given the four version flags (see "Report").

## What is committed

Committed: the scripts, tests, `RESULTS.md` and `results/*.jsonl` (the ARI file, both archives and the revival check `threshold-check.jsonl` included) (records carry no hostname or username; the
host label comes from `BENCH_HOST_LABEL`). Not committed: `cache/` (the 3 GB data file) and `scratch/`
(smoke output, temporary centroids).
