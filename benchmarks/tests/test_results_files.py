# SPDX-FileCopyrightText: 2026-present ogaude <ogaude.code@proton.me>
#
# SPDX-License-Identifier: Apache-2.0

"""Data invariants of the committed emeans-rocm 0.2.6 follow-up results (phase 5)."""

import json
import re
import tomllib
from collections import Counter
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

BENCH = Path(__file__).resolve().parents[1]
RESULTS = BENCH / "results"
OLD = "emeans-rocm 0.2.5"
NEW = "emeans-rocm 0.2.6"
TRITON_FILE = "speed-emeans-rocm-0.2.6.jsonl"
PRE_FILE = "speed-pre-emeans-core.jsonl"

# Timestamps are ISO 8601 with an explicit "+00:00" offset (UTC). The owner's machine runs on CET (UTC+1) in November
# 2026, so local time is UTC+1. A fixed offset avoids depending on a tz database; the quiet-hours rule is checked in
# both UTC and local time so that either reading passes only when the run was outside 23:00-07:00.
CET = timezone(timedelta(hours=1))


def _load(name: str) -> list[dict[str, Any]]:
    lines = (RESULTS / name).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _triton(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in rows if r["method"].startswith("emeans-gpu-triton-")]


def _source(row: dict[str, Any]) -> str | None:
    versions = row.get("versions") or {}  # skipped records can carry versions: null
    return versions.get("emeans_source")


def test_bench_gpu_fork_env_pins_emeans_rocm_0_2_16_exactly() -> None:
    config = tomllib.loads((BENCH / "pyproject.toml").read_text(encoding="utf-8"))
    deps = config["tool"]["hatch"]["envs"]["bench-gpu-fork"]["extra-dependencies"]
    assert [d for d in deps if re.match(r"emeans-rocm\b", d)] == ["emeans-rocm==0.2.16"]
    assert "emeans-core[rocm]" in deps


def test_bench_cpu_env_pins_emeans_core_and_faiss_for_every_env() -> None:
    config = tomllib.loads((BENCH / "pyproject.toml").read_text(encoding="utf-8"))
    deps = config["tool"]["hatch"]["envs"]["bench-cpu"]["dependencies"]
    assert "emeans-core==0.2.6" in deps
    assert "faiss-cpu==1.16.1" in deps


def test_archived_0_2_6_speed_holds_372_ok_triton_records_labelled_0_2_6() -> None:
    triton = _triton(_load(TRITON_FILE))
    assert len(triton) == 372
    assert {r["method"] for r in triton} == {"emeans-gpu-triton-fp32", "emeans-gpu-triton-bf16"}
    assert {_source(r) for r in triton} == {NEW}
    assert {r["status"] for r in triton} == {"ok"}
    assert {r["env"] for r in triton} == {"bench-gpu-fork"}


def test_archived_0_2_6_speed_has_186_unique_cells_each_cold_and_warm() -> None:
    triton = _triton(_load(TRITON_FILE))
    keys = [r["key"] for r in triton]
    assert len(set(keys)) == 372  # no duplicate record
    timings: dict[str, set[str]] = {}
    for r in triton:
        cell = r["key"].rsplit("|", 1)[0]
        assert r["key"].endswith("|" + r["timing"])
        timings.setdefault(cell, set()).add(r["timing"])
    assert len(timings) == 186
    assert all(t == {"cold", "warm"} for t in timings.values())


def test_pre_emeans_core_speed_records_keep_the_faiss_cpu_label() -> None:
    rows = [r for r in _load(PRE_FILE) if not r["method"].startswith("emeans-gpu-triton-")]
    native = [r for r in rows if r["method"] == "emeans-gpu-native-fp32"]
    cpu = [r for r in rows if r["method"] == "emeans-cpu"]
    assert len(native) == 186
    assert len(cpu) == 186
    assert {_source(r) for r in native + cpu} == {"faiss-cpu"}
    # no non-Triton record may claim an emeans-rocm version it was not run with
    assert not [r for r in rows if (_source(r) or "").startswith("emeans-rocm")]


def test_precision_jsonl_has_48_records_all_labelled_0_2_6() -> None:
    rows = _load("precision.jsonl")
    assert len(rows) == 48
    assert {_source(r) for r in rows} == {NEW}
    assert len({r["key"] for r in rows}) == 48
    gpu_variants = [v for r in rows for v in r["variants"].values() if v["backend"] == "gpu-triton"]
    assert gpu_variants
    assert {v["emeans_source"] for v in gpu_variants} == {NEW}


def test_baseline_0_2_5_files_stay_labelled_0_2_5() -> None:
    speed = _load("speed-emeans-rocm-0.2.5.jsonl")
    precision = _load("precision-emeans-rocm-0.2.5.jsonl")
    assert len(speed) == 372
    assert len(precision) == 48
    assert {_source(r) for r in speed + precision} == {OLD}
    assert {r["status"] for r in speed} == {"ok"}
    assert {r["method"] for r in speed} == {"emeans-gpu-triton-fp32", "emeans-gpu-triton-bf16"}


def test_version_ari_file_compares_0_2_5_against_0_2_6() -> None:
    rows = _load("version-ari-emeans-rocm-0.2.5-0.2.6.jsonl")
    assert len(rows) == 8
    assert Counter((r["old_source"], r["new_source"]) for r in rows) == {(OLD, NEW): 8}


def _stamps(rows: list[dict[str, Any]]) -> list[datetime]:
    out = []
    for r in rows:
        stamp = datetime.fromisoformat(r["timestamp"])
        assert stamp.tzinfo is not None, f"timestamp without offset: {r['timestamp']}"
        out.append(stamp)
    return out


def test_0_2_6_runs_stayed_outside_the_23_to_07_quiet_hours() -> None:
    stamps = _stamps(_triton(_load(TRITON_FILE))) + _stamps(_load("precision.jsonl"))
    assert len(stamps) == 372 + 48
    for stamp in stamps:
        for zone in (UTC, CET):
            hour = stamp.astimezone(zone).hour
            assert 7 <= hour < 23, f"{stamp.isoformat()} falls in quiet hours ({zone})"


def test_speed_jsonl_holds_the_lloyd_records_and_every_emeans_record_names_its_core() -> None:
    rows = _load("speed.jsonl")
    lloyd = [r for r in rows if r["method"] in ("faiss-lloyd", "sklearn-lloyd")]
    assert len(lloyd) == 294
    assert Counter(r["method"] for r in lloyd) == {"faiss-lloyd": 186, "sklearn-lloyd": 108}
    for r in rows:
        if r["method"] not in ("faiss-lloyd", "sklearn-lloyd"):
            assert (r.get("versions") or {}).get("emeans_core"), f"no emeans_core in {r['key']}"


# Methods whose defaults-grid records are measured, with the hatch env and engine label of their records.
DEFAULTS_DONE = ("emeans-cpu", "emeans-gpu-native-fp32", "emeans-gpu-triton-fp32", "emeans-gpu-triton-bf16")
GPU_ORIGIN = {
    "emeans-gpu-native-fp32": ("bench-gpu", "faiss-cpu 1.16.1", "gpu-pytorch", "fp32"),
    "emeans-gpu-triton-fp32": ("bench-gpu-fork", "emeans-rocm 0.2.16", "gpu-triton", "fp32"),
    "emeans-gpu-triton-bf16": ("bench-gpu-fork", "emeans-rocm 0.2.16", "gpu-triton", "bf16"),
}
DEFAULTS_SIZES = {(1_000, 32), (10_000, 100), (10_000, 1_000), (100_000, 100)}
SETTING_RECIPES = {"haystack": (5.0, "sample"), "p20-sample": (20.0, "sample"), "p5-kpp": (5.0, "k-means++")}


def _defaults(method: str) -> list[dict[str, Any]]:
    return [r for r in _load("defaults.jsonl") if r["method"] == method]


def test_defaults_jsonl_holds_the_full_small_size_grid_per_finished_method() -> None:
    for method in DEFAULTS_DONE:
        rows = _defaults(method)
        assert len(rows) == 640, method
        assert all(r["status"] == "ok" for r in rows)
        assert len({r["key"] for r in rows}) == 640
        assert Counter(r["timing"] for r in rows) == {"cold": 320, "warm": 320}
        assert {(r["n"], r["k"]) for r in rows} == DEFAULTS_SIZES
        assert {r["data"] for r in rows} == {"random", "cohere"}
        assert {r["seed"] for r in rows} == set(range(10))
        assert Counter(r["setting"] for r in rows) == dict.fromkeys(("haystack", "p20-sample", "p5-kpp", "core"), 160)


def test_defaults_records_name_emeans_core_0_2_6_and_one_package_version() -> None:
    for method in DEFAULTS_DONE:
        rows = _defaults(method)
        assert {r["versions"]["emeans_core"] for r in rows} == {"0.2.6"}
        assert len({r["versions"]["emeans_haystack"] for r in rows}) == 1


def test_defaults_records_used_the_passes_and_seeding_of_their_setting() -> None:
    for method in DEFAULTS_DONE:
        for r in _defaults(method):
            # every small size has n x k <= 1e7, where the emeans-core defaults are 20 passes with k-means++
            passes, init = SETTING_RECIPES.get(r["setting"], (20.0, "k-means++"))
            assert (r["passes_used"], r["init_used"]) == (passes, init), r["key"]


def test_defaults_runs_stayed_inside_07_to_23_local_time() -> None:
    for method in DEFAULTS_DONE:
        for r in _defaults(method):
            assert 7 <= datetime.fromisoformat(r["timestamp"]).astimezone(CET).hour < 23, r["key"]


def _spot_check() -> list[dict[str, Any]]:
    return [r for r in _load("speed.jsonl") if (r.get("versions") or {}).get("emeans_core") == "0.2.6"]


def test_speed_jsonl_holds_the_spot_check_of_every_method_on_emeans_core_0_2_6() -> None:
    rows = _spot_check()
    assert len(_load("speed.jsonl")) == 294 + 64
    assert Counter(r["method"] for r in rows) == dict.fromkeys(DEFAULTS_DONE, 16)
    assert len({r["key"] for r in rows}) == 64
    assert {(r["data"], r["seed"], r["kind"]) for r in rows} == {("cohere", 0, "main")}
    sizes = {(n, k) for n in (100_000, 1_000_000) for k in (1024, 4096, 16384, 65536)}
    for method in DEFAULTS_DONE:
        assert {(r["n"], r["k"]) for r in rows if r["method"] == method} == sizes, method
    assert all(r["status"] == "ok" for r in rows if r["timing"] == "cold")
    assert all(r["init_used"] == "given" for r in rows if r["status"] == "ok")
    assert all(7 <= datetime.fromisoformat(r["timestamp"]).astimezone(CET).hour < 23 for r in rows)


def test_gpu_records_ran_on_the_engine_their_method_names() -> None:
    rows = [r for r in _load("defaults.jsonl") + _spot_check() if r["method"] in GPU_ORIGIN]
    assert len(rows) == 3 * (640 + 16)
    for r in rows:
        assert (r["env"], _source(r), r["backend"], r["precision"]) == GPU_ORIGIN[r["method"]], r["key"]


def test_emeans_core_records_have_one_package_version_per_env() -> None:
    versions: dict[str, set[str]] = {}
    for r in _load("defaults.jsonl") + _spot_check():
        assert not (_source(r) or "").startswith("mixed"), r["key"]
        versions.setdefault(r["env"], set()).add(r["versions"]["emeans_haystack"])
    assert set(versions) == {"bench-cpu", "bench-gpu", "bench-gpu-fork"}
    assert all(len(v) == 1 for v in versions.values()), versions


def test_ari_file_covers_the_four_methods_and_the_spot_check() -> None:
    rows = _load("defaults-ari.jsonl")
    small = [r for r in rows if (r["n"], r["k"]) in DEFAULTS_SIZES]
    seeds = [r for r in small if r["comparison"] == "seeds"]
    assert {r["method_a"] for r in seeds} == set(DEFAULTS_DONE)
    assert len(seeds) == 4 * 4 * 4 * 2  # methods x settings x sizes x data sets
    assert {len(r["ari"]) for r in seeds} == {45}  # pairs of 10 seeds
    assert {len(r["ari"]) for r in small if r["comparison"] != "seeds"} == {10}
    # the existing sizes have one seed: CPU against each GPU method, no ARI between seeds
    main = [r for r in rows if (r["n"], r["k"]) not in DEFAULTS_SIZES]
    assert len(main) == 8 * 3
    assert {(r["data"], r["method_a"], tuple(r["seeds"])) for r in main} == {("cohere", "emeans-cpu", (0,))}
    assert {r["method_b"] for r in main} == set(GPU_ORIGIN)


def test_threshold_check_supports_the_ranges_the_notes_quote() -> None:
    rows = _load("threshold-check.jsonl")
    assert len(rows) == 134
    assert {r["faiss"] for r in rows} == {"1.16.1"}
    cells: dict[tuple[Any, ...], dict[Any, float]] = {}
    for r in rows:
        cell = (r["data"], r["n"], r["k"], r["passes"], r["seed"])
        cells.setdefault(cell, {})[r["unused_threshold"]] = r["objective"]
    assert len(cells) == 67
    assert all(set(v) == {0.1, None} for v in cells.values())

    def span(data: set[str], n: int, k: int) -> tuple[float, float]:
        found = [(v[None] / v[0.1] - 1) * 100 for c, v in cells.items() if c[0] in data and c[1:3] == (n, k)]
        return round(min(found), 1), round(max(found), 1)

    assert span({"cohere"}, 100_000, 4096) == (-0.9, -0.6)
    assert span({"cohere"}, 100_000, 16384) == (0.6, 0.6)
    assert span({"cohere", "random"}, 10_000, 1000) == (0.2, 0.8)
    assert span({"cohere"}, 100_000, 65536) == (-6.1, -5.8)
