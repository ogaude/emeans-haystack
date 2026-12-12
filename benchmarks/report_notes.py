# SPDX-FileCopyrightText: 2026-present ogaude <ogaude.code@proton.me>
#
# SPDX-License-Identifier: Apache-2.0

"""
Fixed text of RESULTS.md: decisions, run conditions and quoted claims that the records cannot hold.

Everything measured is computed by `report.py` from the records; this module only holds what was decided or
observed outside them (how the runs were scheduled, which records were replaced and why).
"""

# The claims are quoted from `faiss/contrib/e_means/README.md` as shipped in the faiss-cpu 1.16.0 wheel.
UPSTREAM_SOURCE = "`faiss/contrib/e_means/README.md` in the faiss-cpu 1.16.0 wheel"
CLAIM_EPOCHS = (
    "On most [Lloyd's] k-means applications, e-means can achieve the same loss in about 10 times fewer epochs."
)
CLAIM_FIVE = "A value of 5 is typically sufficient to beat Lloyd's loss at convergence."
CLAIM_WALL = (
    "e-means delivers a **~10x speedup in epochs and wall-clock** while achieving **lower loss** compared to "
    "Lloyd's k-means"
)
CLAIM_GPU = "GPUs are much faster, so we recommend using them for configurations where n x k > 10^10"

# Cuts and choices made for time or memory, with their reason and what they hide. Rows whose numbers live in the
# records or in run_grid.py are built in report.py; these rows describe run conditions the records do not hold.
STATIC_CUTS: tuple[tuple[str, str, str], ...] = (
    (
        (
            "CPU cells ran with 8 of the 10 cores (`BENCH_THREADS=8`), `nice 19`, a systemd memory cap of 12 GiB and "
            "swap off"
        ),
        "keep the machine usable and stop one cell from taking all RAM during multi-day runs",
        "CPU timings at 10 threads; CPU s/pass would likely be somewhat lower with all cores",
    ),
    (
        "GPU cells ran with the default 10 host threads; at the small sizes of the defaults section with 8",
        "the GPU does the work; host threads only feed it",
        "nothing measured here; CPU and GPU thread counts differ, so GPU-vs-CPU ratios are host-specific",
    ),
    (
        "No heavy runs 23:00-07:00 (owner rule); a watcher stopped each grid at 22:00 after the running cell",
        "quiet hours on a shared personal machine",
        "the CPU grid ran over 2026-11-23 to 2026-11-26, so CPU rows come from different days",
    ),
    (
        (
            "Load-contaminated cell-seeds were rerun: 6 cell-seeds (cold and warm, 12 records) across 4 cells, "
            "dropped and rerun on 2026-11-26 on a quiet machine, the drop logged with the dropped lines kept"
        ),
        (
            "concurrent jobs on the machine (development work, an image-model probe, a container that pushed the "
            "machine into swap) had inflated their per-pass times"
        ),
        "the first, slower timings of those cell-seeds; they are kept locally, not published",
    ),
    (
        "scikit-learn cohere records (54) were dropped and rerun on 2026-11-24 after a scoring fix",
        "its centroids were off the unit sphere and scored on a different geometry than the other methods",
        "nothing: the replaced records were wrong, not slow",
    ),
    (
        (
            "The precision study's memory cap was raised from 12 to 16 GiB mid-run (2026-11-26) after 1563 cgroup "
            "`memory.max` events; 0 OOM kills, peak 12.07 GiB"
        ),
        "the study was being throttled at the cap",
        "precision results are unaffected (deterministic fits); its train times are not used anywhere",
    ),
    (
        (
            "Precision guidance: option B (owner, 2026-11-23); the random-data spike contradictions of the 0.2.6 "
            "records were accepted by the owner on 2026-11-27 (those of the 0.2.5 records on 2026-11-23)"
        ),
        (
            "on random data FP16/BF16 drift equals or slightly exceeds the FP32 other-seed drift; the guidance adds "
            "a caution instead of a claim"
        ),
        "nothing; the contradictions are listed in the Precision section",
    ),
    (
        (
            "`sklearn-lloyd` on spherical data is Euclidean Lloyd on unit-norm rows with one projection of the final "
            "centroids to unit length (scikit-learn has no spherical mode)"
        ),
        (
            "scikit-learn is a reference point; `faiss-lloyd` (`spherical=True`, normalised every iteration) is the "
            "true spherical Lloyd baseline"
        ),
        "how true spherical Lloyd would behave in scikit-learn; read spherical comparisons against `faiss-lloyd`",
    ),
)

# Cell-seeds kept although slower than a clean rerun of the same work: (kept key, reference key, label).
KEPT_SLOW: tuple[tuple[str, str, str], ...] = (
    (
        "emeans-cpu|random|1000000|4096|euclidean|0|main|default|cold",
        "emeans-cpu|random|1000000|4096|euclidean|2|main|default|cold",
        "emeans-cpu random 1M x 4096 seed 0 (vs seed 2)",
    ),
    (
        "emeans-cpu|random|1000000|4096|euclidean|1|main|default|cold",
        "emeans-cpu|random|1000000|4096|euclidean|2|main|default|cold",
        "emeans-cpu random 1M x 4096 seed 1 (vs seed 2)",
    ),
    (
        "faiss-lloyd|cohere|1000000|16384|spherical|1|main|default|cold",
        "faiss-lloyd|cohere|1000000|16384|spherical|1|sweep|25|cold",
        "faiss-lloyd cohere 1M x 16384 seed 1 main (vs its 25-pass sweep point)",
    ),
)

GPU_ENGINE_NOTE = (
    "In the main tables and the pass sweep, the Triton rows (`emeans-gpu-triton-fp32`, `emeans-gpu-triton-bf16`) ran "
    "on `emeans-rocm` 0.2.6 from PyPI on 2026-11-27, and so did the precision study, with `unused_threshold=0.1` "
    "passed explicitly (mass-based, the default of 0.2.5 and of stock faiss 1.16.0; the default of 0.2.6 itself is "
    "cost-based revival and is not used here). The native rows (`emeans-gpu-native-fp32`) ran on 2026-11-22 on the "
    "stock e-means engine of faiss-cpu 1.16.0 through plain PyTorch (recorded as `faiss-cpu`). These records are kept "
    "in `results/speed-emeans-rocm-0.2.6.jsonl` (Triton) and `results/speed-pre-emeans-core.jsonl` (native GPU and "
    "CPU). The current versions, `emeans-rocm` 0.2.16 and faiss-cpu 1.16.1 through emeans-core 0.2.6, are in the spot "
    "check and in the defaults section; the precision study was not rerun on them. The 0.2.5 records are kept in "
    "`results/speed-emeans-rocm-0.2.5.jsonl` and `results/precision-emeans-rocm-0.2.5.jsonl` and are compared with the "
    "0.2.6 records below."
)

FORK_NOTE = (
    "Before 0.2.5 was published, the Triton cells and the precision study ran on an earlier build of the "
    "author's e-means-rocm fork (commit not recorded). Those records were replaced on 2026-11-26 by the 0.2.5 "
    "rerun, which the 0.2.6 rerun of 2026-11-27 replaced in turn (the 0.2.5 records are kept in labelled files). "
    "The fork records are kept locally and are not published. This comparison is computed from them only when "
    "`report.py` is given `--fork-speed` and `--fork-precision`."
)

OPTION_B_CAUTION = (
    "Use FP32 when stable `cluster_id`s matter: at about 100k rows, FP16 and BF16 change document assignments "
    "almost as much as reseeding does (owner decision, option B, 2026-11-23)."
)

VERSION_NOTE = (
    "Both versions ran the same Triton cells with the same seeds and starting centroids. emeans-haystack passes "
    "`unused_threshold=0.1` (mass-based revival), which equals the default of 0.2.5, so the 0.2.5 records (made with "
    "no explicit threshold) and the 0.2.6 records use the same revival rule. `emeans-rocm` 0.2.6 places revived "
    "centroids along the donor's long axis (upstream faiss change #5975), so centroids can still differ. The 0.2.5 "
    "records are kept in `results/speed-emeans-rocm-0.2.5.jsonl` and `results/precision-emeans-rocm-0.2.5.jsonl`; "
    "the ARI figures come from `compare_versions.py`."
)

VERSION_ARI_CUT: tuple[str, str, str] = (
    (
        "ARI between 0.2.5 and 0.2.6 on 8 settings x 3 seeds only (n = 100k, k = 1024 and 4096, random and Cohere, "
        "Triton FP32 and BF16)"
    ),
    (
        "the 0.2.5 grid kept no centroids or assignments; a full 0.2.5 rerun with saved centroids would cost about 5 "
        "more GPU hours and 6-7 GB"
    ),
    (
        "assignment agreement at 1M rows, at k = 16384 and 65536 and on sweep cells; objectives and times are "
        "compared on all 62 Triton cells x 3 seeds (186 cell-seed runs per timing)"
    ),
)

# Owner history, shown only while the records match it (report.py checks the counts): the number of spike
# contradictions in the 0.2.6 precision records the owner accepted on 2026-11-27, and the smoke-gate outcome
# (settings, settings passing the objective part, settings passing the ARI part) the owner overrode on 2026-11-27.
ACCEPTED_CONTRADICTIONS_026 = 6
VERSION_GATE_RECORDED = (8, 5, 8)

VERSION_GATE_UNMATCHED = (
    "Gate history: the smoke gate run before the full 0.2.6 rerun failed (exit 3) and was overridden by the owner on "
    "2026-11-27. The ARI records given here do not match that run's outcome, so its details are not repeated."
)

VERSION_GATE_NOTE = (
    "Gate and override: before the full 0.2.6 rerun, a smoke gate on the 100k subset (8 settings x 3 seeds) "
    "passed its assignment part in 8 of 8 settings and its objective part in 5 of 8; the 3 failures were all "
    "bf16 (two with a better objective than the 0.2.5 range, random k = 4096 worse by 0.020 against a 0.95 seed "
    "spread), so the gate result is a failure (exit 3). The owner then checked bf16 on 6 seeds: 0.2.6 is never "
    "worse than 0.2.5 there, and at random k = 1024 and Cohere k = 4096 it is better than every 0.2.5 value. On that "
    "evidence the owner overrode the gate on 2026-11-27 and the full rerun went ahead."
)

VERSION_CENTROIDS_NOTE = (
    "What this means for users: models saved with an earlier version load and assign unchanged, because assignment "
    "from saved centroids does not depend on the engine version. A refit on emeans-rocm 0.2.6 gives GPU centroids at "
    "d > 2 whose assignments (`cluster_id`s) differ from those of a 0.2.5 fit about as much as a different seed does "
    "(ARI paragraph above), because 0.2.6 places revived centroids differently (same revival rule, different split "
    "placement). The objectives stay close (main-cell objective lines above)."
)

VERSION_TIME_NOTE = (
    "Timings, as measured: the Triton fit times of 0.2.6 are about those of 0.2.5 when cold (median ratio in the "
    "speed line above) and shorter when warm. The whole runs took longer: "
    "the grid 4 h 35 min against 3 h 58 min (about 16 %), "
    "the precision study 4964 s against about 4006 s (about 24 %). "
    "These wall times include everything around the fits and are not interpreted "
    "here; speed is not the claim of this page."
)

# The spot check: the existing sizes were not rerun in full on emeans-core (owner, 2026-12-09). The main tables keep the
# published records and the rerun cells are shown beside them (owner, 2026-12-12).
PUBLISHED_VERSIONS_NOTE = (
    "- Versions: the e-means figures of this headline, of the main tables and of the pass sweep were measured in "
    "November 2026, before the package moved to emeans-core. A spot check on the current versions (below) covers main "
    "cells only, not the pass sweep."
)

SPOT_CHECK_NOTE = (
    "Between the two runs the package moved from its own e-means backend to emeans-core, faiss-cpu went from 1.16.0 to "
    "1.16.1 and `emeans-rocm` from 0.2.6 to 0.2.16. A difference on the GPU can therefore come from the new "
    "`emeans-rocm` version as well as from the move to emeans-core; the table does not separate them. The lower "
    "objective at 100000 x 65536 on the CPU comes from faiss-cpu 1.16.1, which places revived centroids differently: a "
    "direct faiss run with the same seed and the same `unused_threshold=0.1` gives nearly the same objective as the "
    "rerun, 0.06534 against 0.06532 (seed 0, `results/threshold-check.jsonl`). That cell has about 1.5 rows per "
    "centroid, where revival matters most. The CPU times are mostly shorter than the published ones, most at k = 1024; "
    "the cause was not looked into."
)

NATIVE_SLOWDOWN_NOTE = (
    "Native FP32 is slower on the current versions, most at small k. The cause is faiss-cpu 1.16.1, not emeans-core: "
    "direct faiss calls without emeans-core show it too (warm, 1.16.0 -> 1.16.1: 0.27 -> 0.45 s at 100000 x 1024, "
    "2.45 -> 4.28 s at 1000000 x 1024, 5.74 -> 7.67 s at 1000000 x 4096). faiss 1.16.1 keeps statistics for placing "
    "revived centroids, which costs a second accumulation per batch on the plain PyTorch path; with that tracking "
    "switched off, 1.16.1 was as fast as 1.16.0 (1000000 x 1024 and x 16384). In return the objective was 0.05 % and "
    "0.10 % lower at those two sizes (one seed). The Triton kernels do this in one step and did not slow down the "
    "same way. The direct faiss figures in this paragraph were measured by hand and have no committed records; the "
    "spot check above, which compares the whole packages, has objective changes of +0.01 % and -0.09 % at those two "
    "sizes."
)

REVIVAL_NOTE = (
    "Revival rule: emeans-core 0.2.6 passes `unused_threshold=0.1` (mass-based revival), and every e-means figure on "
    "this page was made with mass-based revival. faiss-cpu 1.16.1 also added a cost-based revival rule as its "
    "default (`unused_threshold=None`). Over 67 CPU pairs with the same starts (`results/threshold-check.jsonl`, faiss "
    "called directly, up to 3 seeds, 5 and 20 passes) it gave no consistent gain: the objective "
    "was 0.6 to 0.9 % lower at Cohere 100000 x 4096, but 0.6 % "
    "higher at Cohere 100000 x 16384 and 0.2 to 0.8 % higher at 10000 x 1000 (both data sets). The exception is Cohere "
    "100000 x 65536, where it was 5.8 to 6.1 % lower in about the same time. No other size that close to one row per "
    "centroid was measured. The package keeps 0.1 (owner, 2026-12-12)."
)

WARM_COPY_NOTE = (
    "Warm GPU times of the spot check and of the defaults grid: the host-to-device copy added to them is the copy of "
    "the cold fit, because the copy of the warm fit was not saved. That copy is at most 26 % of a warm time in a row "
    "(Triton BF16, 100000 x 100, 5 passes) and under 10 % in most rows, so the warm times are off by less than that "
    "wherever the warm copy was the shorter one. Cold times, objectives and the published figures of November 2026 "
    "are not affected. The recording is fixed for later runs; these cells were not rerun (owner, 2026-12-12)."
)

SPOT_CHECK_CUTS: tuple[tuple[str, str, str], ...] = (
    (
        (
            "The main grid and the pass sweep were not rerun on emeans-core 0.2.6, faiss-cpu 1.16.1 and emeans-rocm "
            "0.2.16; a spot check of 8 Cohere main cells with one seed replaces the rerun (owner, 2026-12-09)"
        ),
        "a full e-means rerun costs many hours of CPU time on a shared personal machine",
        (
            "on the current versions: passes to the same objective, random data at the existing sizes and the spread "
            "over seeds; the headline rests on the November 2026 records"
        ),
    ),
    (
        "The Lloyd baselines were not rerun; they ran on faiss-cpu 1.16.0, the spot check on 1.16.1",
        "cost, and the change under test is the e-means engine",
        "any change of `faiss.Kmeans` between 1.16.0 and 1.16.1",
    ),
    (
        "Imports are timed for the CPU methods at the existing sizes only; the import of PyTorch is never timed",
        (
            "the Lloyd baselines were timed with their imports and were not rerun; a GPU method imports PyTorch in the "
            "check that it can run, before the clock starts"
        ),
        (
            "cold times of the two parts cannot be compared with each other, and a first GPU fit in a new process also "
            "waits for PyTorch to load"
        ),
    ),
    (
        (
            "82 CPU records of the defaults grid were dropped and run again on 2026-12-11: other jobs on the machine "
            "had made them about 2.5 times slower"
        ),
        "the timings described the load, not the method",
        "the first, slower timings; they are kept locally, not published",
    ),
    (
        "Revival with `unused_threshold=None` was checked on the CPU only, with one size near one row per centroid",
        "the package does not use it; the owner chose not to measure more sizes (2026-12-12)",
        "how it behaves on the GPU and at other sizes with few rows per centroid",
    ),
)

# The owner's decision on the defaults; rendered at the top of the defaults section when not empty.
DEFAULTS_DECISION = (
    "Decision (owner, 2026-12-12): emeans-haystack 0.2.0 ships `nepochs=None` (20 passes when n x k is at most 1e7, "
    "otherwise 5), seeding by sampling rows, and `gpu_threshold` = 1e7 in the fitter and the clusterer. Up to 0.1.3 it "
    "was 5 passes and 1e10; the seeding is unchanged, and a new `init` parameter offers k-means++. The passes rest on "
    "the setting `p20-sample` at the small sizes, whose objective is lower than that of `haystack` in the median of "
    "every row of `The three effects`. The seeding rests on `p5-kpp` and `core`: k-means++ gives no consistent gain "
    "and costs the most time on the GPU. The GPU limit rests on `Where the GPU starts to pay` and on the cold times of "
    "`p20-sample` at n x k = 1.0e7, where emeans-rocm beats the CPU and the stock engine does not; loading PyTorch "
    "is not in these times and comes on top in a new process. No figure was rerun for this choice: every benchmark run "
    "states its passes, seeding and device."
)
