# SPDX-FileCopyrightText: 2026-present ogaude <ogaude.code@proton.me>
#
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import defaults_ari as da
from methods import METHODS, SETTINGS
from report_util import ari_records, source_digest
from run_grid import Cell, defaults_grid, labels_path

CPU = "emeans-cpu"
GPU = "emeans-gpu-triton-fp32"
NATIVE = "emeans-gpu-native-fp32"
BF16 = "emeans-gpu-triton-bf16"
N = 60
SMALL = (N, 5)  # n * k below the core threshold, so core's choice for it is the CPU
SMALL_GPU = (N, 20_000)  # n * k above 1e6: core picks the GPU
MAIN = (N, 4)


def make_record(cell: Cell, tmp_path: Path, *, labels: np.ndarray | None = None, core: str | None = da.EXPECTED_CORE,
                write: bool = True) -> dict[str, Any]:  # fmt: skip
    spec = METHODS[cell.method]
    source = da.EXPECTED_ROCM if "triton" in cell.method else "faiss-cpu 1.16.1"
    record = {
        "key": f"{cell.key}|cold", "timing": "cold", "method": cell.method, "engine": spec.engine,
        "device": spec.device, "n": cell.n, "k": cell.k, "data": cell.data, "mode": cell.mode, "seed": cell.seed,
        "kind": cell.kind, "passes_requested": cell.passes, "setting": cell.setting, "status": "ok",
        "seconds": 1.0, "versions": {"emeans_core": core, "emeans_source": source},
    }  # fmt: skip
    if write:
        directory = tmp_path / "labels"
        directory.mkdir(exist_ok=True)
        if labels is None:
            labels = np.random.default_rng(cell.seed + 1000 * len(cell.key)).integers(0, 4, size=cell.n)
        np.save(directory / labels_path(Path(), cell).name, labels.astype(np.int32))
    return record


def defaults_records(tmp_path: Path, methods: list[str], seeds: tuple[int, ...], size: tuple[int, int] = SMALL,
                     **kw: Any) -> list[dict[str, Any]]:  # fmt: skip
    return [make_record(c, tmp_path, **kw) for c in defaults_grid(methods, ["random"], seeds, [size])]


def main_records(tmp_path: Path, methods: list[str], seeds: tuple[int, ...], size: tuple[int, int] = MAIN) -> list:
    return [make_record(Cell(m, "random", size[0], size[1], s, "main", None), tmp_path) for m in methods for s in seeds]


def run(
    defaults: list, speed: list, tmp_path: Path, size: tuple[int, int] = SMALL, seeds: tuple[int, ...] = (0, 1, 2)
) -> tuple[list[dict[str, Any]], list[str]]:
    return da.compute(
        defaults, speed, tmp_path / "labels", datasets=("random",), defaults_sizes=[size], defaults_seeds=seeds,
        main_sizes=[MAIN], main_seeds=seeds,
    )  # fmt: skip


def by(lines: list[dict[str, Any]], comparison: str) -> list[dict[str, Any]]:
    return [x for x in lines if x["comparison"] == comparison]


def test_equal_and_renamed_labels_give_one(tmp_path: Path) -> None:
    labels = np.random.default_rng(0).integers(0, 4, size=N)
    renamed = (labels + 1) % 4
    defaults = []
    for setting, array in (("haystack", labels), ("core", renamed), ("p5-kpp", labels), ("p20-sample", labels)):
        defaults += [make_record(Cell(CPU, "random", *SMALL, s, "defaults", SETTINGS[setting].nepochs, setting),
                                 tmp_path, labels=array) for s in (0, 1)]  # fmt: skip
    lines, _ = run(defaults, [], tmp_path, seeds=(0, 1))
    pair = next(x for x in by(lines, "setting") if (x["setting_a"], x["setting_b"]) == ("p5-kpp", "haystack"))
    assert pair["ari"] == [1.0, 1.0]
    core = next(x for x in by(lines, "setting") if (x["setting_a"], x["setting_b"]) == ("core", "haystack"))
    assert core["ari"] == [1.0, 1.0]
    assert core["ari_median"] == core["ari_min"] == core["ari_max"] == 1.0


def test_seed_comparisons_count_pairs(tmp_path: Path) -> None:
    ten = tuple(range(10))
    lines, absent = run(defaults_records(tmp_path, [CPU], ten), [], tmp_path, seeds=ten)
    seeds = by(lines, "seeds")
    assert len([x for x in seeds if x["n"] == N and x["k"] == 5]) == len(SETTINGS)
    assert all(len(x["ari"]) == 45 and len(x["seeds"]) == 45 for x in seeds)
    assert (CPU + " (defaults grid)") not in absent
    three = (0, 1, 2)
    speed = main_records(tmp_path, [CPU], three)
    lines, _ = run([], speed, tmp_path, seeds=three)
    (only,) = by(lines, "seeds")
    assert len(only["ari"]) == 3
    assert only["setting_a"] is None


def test_device_and_default_set_comparisons_small_sizes(tmp_path: Path) -> None:
    defaults = defaults_records(tmp_path, [CPU, GPU], (0, 1), SMALL)
    lines, _ = run(defaults, [], tmp_path, SMALL, (0, 1))
    (default_set,) = by(lines, "default-sets")
    assert (default_set["method_a"], default_set["setting_a"]) == (CPU, "haystack")
    assert (default_set["method_b"], default_set["setting_b"]) == (CPU, "core")
    assert len(by(lines, "device")) == len(SETTINGS)
    big = defaults_records(tmp_path, [CPU, GPU], (0, 1), SMALL_GPU)
    lines, _ = run(big, [], tmp_path, SMALL_GPU, (0, 1))
    (default_set,) = by(lines, "default-sets")
    assert (default_set["method_b"], default_set["setting_b"]) == (GPU, "core")


def test_main_sizes_use_default_sets_below_and_device_above_1e10(tmp_path: Path) -> None:
    speed = main_records(tmp_path, [CPU, GPU], (0, 1, 2), MAIN)
    lines, _ = run([], speed, tmp_path)
    assert [x["comparison"] for x in lines if x["method_a"] != x["method_b"]] == ["default-sets"]
    big = (N, 200_000_000)
    speed = main_records(tmp_path, [CPU, GPU], (0, 1, 2), big)
    lines, _ = da.compute([], speed, tmp_path / "labels", datasets=("random",), defaults_sizes=[SMALL],
                          defaults_seeds=(0, 1, 2), main_sizes=[big], main_seeds=(0, 1, 2))  # fmt: skip
    assert [x["comparison"] for x in lines if x["method_a"] != x["method_b"]] == ["device"]


def test_other_core_version_exits_with_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    for core in ("0.1.9", None):
        defaults = defaults_records(tmp_path, [CPU], (0, 1), core=core)
        with pytest.raises(SystemExit) as exc:
            run(defaults, [], tmp_path, seeds=(0, 1))
        assert exc.value.code == 2
        assert "emeans_core" in capsys.readouterr().err


def test_triton_records_of_another_rocm_version_exit_with_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    speed = main_records(tmp_path, [GPU], (0, 1, 2))
    speed[0]["versions"]["emeans_source"] = "emeans-rocm 0.2.6"
    with pytest.raises(SystemExit) as exc:
        run([], speed, tmp_path)
    assert exc.value.code == 2
    assert "emeans-rocm 0.2.6" in capsys.readouterr().err


def test_missing_label_file_exits_with_2_and_names_it(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    defaults = defaults_records(tmp_path, [CPU], (0, 1))
    victim = Cell(CPU, "random", *SMALL, 1, "defaults", SETTINGS["core"].nepochs, "core")
    missing = tmp_path / "labels" / labels_path(Path(), victim).name
    missing.unlink()
    with pytest.raises(SystemExit) as exc:
        run(defaults, [], tmp_path, seeds=(0, 1))
    assert exc.value.code == 2
    assert str(missing) in capsys.readouterr().err


def test_label_file_of_the_wrong_length_exits_with_2(tmp_path: Path) -> None:
    defaults = defaults_records(tmp_path, [CPU], (0, 1))
    victim = Cell(CPU, "random", *SMALL, 0, "defaults", SETTINGS["haystack"].nepochs, "haystack")
    np.save(tmp_path / "labels" / labels_path(Path(), victim).name, np.zeros(N + 1, dtype=np.int32))
    with pytest.raises(SystemExit) as exc:
        run(defaults, [], tmp_path, seeds=(0, 1))
    assert exc.value.code == 2


def test_pickled_label_file_is_refused(tmp_path: Path) -> None:
    defaults = defaults_records(tmp_path, [CPU], (0, 1))
    victim = Cell(CPU, "random", *SMALL, 0, "defaults", SETTINGS["haystack"].nepochs, "haystack")
    np.save(tmp_path / "labels" / labels_path(Path(), victim).name, np.array([{"a": 1}] * N, dtype=object),
            allow_pickle=True)  # fmt: skip
    with pytest.raises(SystemExit) as exc:
        run(defaults, [], tmp_path, seeds=(0, 1))
    assert exc.value.code == 2


def test_sources_digest_covers_the_records_of_left_out_methods(tmp_path: Path) -> None:
    defaults = defaults_records(tmp_path, [CPU], (0, 1))
    partial = defaults_records(tmp_path, [GPU], (0, 1))[:3]  # incomplete: left out of the comparisons
    lines, absent = run([*defaults, *partial], [], tmp_path, seeds=(0, 1))
    assert f"{GPU} (defaults grid)" in absent
    expected = source_digest(ari_records([*defaults, *partial], []))
    assert lines
    assert all(x["sources"] == expected for x in lines)
    assert expected["records"] == len(defaults) + 3
    assert all(x["emeans_core"] == da.EXPECTED_CORE for x in lines)
    assert all(GPU not in (x["method_a"], x["method_b"]) for x in lines)


def test_cpu_only_records_write_cpu_lines_and_name_absent_methods(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    defaults = defaults_records(tmp_path, [CPU], (0, 1, 2))
    speed = main_records(tmp_path, [CPU], (0, 1, 2))
    for name, records in (("defaults.jsonl", defaults), ("speed.jsonl", speed)):
        (tmp_path / name).write_text("".join(json.dumps(r) + "\n" for r in records))
    monkeypatch.setattr(da, "DATASET_NAMES", ("random",))
    monkeypatch.setattr(da, "DEFAULTS_SIZES", [SMALL])
    monkeypatch.setattr(da, "DEFAULTS_SEEDS", (0, 1, 2))
    monkeypatch.setattr(da, "MAIN_SIZES", [MAIN])
    monkeypatch.setattr(da, "SEEDS", (0, 1, 2))
    args = ["--defaults", str(tmp_path / "defaults.jsonl"), "--speed", str(tmp_path / "speed.jsonl"),
            "--labels", str(tmp_path / "labels"), "--out", str(tmp_path / "out" / "ari.jsonl")]  # fmt: skip
    assert da.main(args) == 0
    printed = capsys.readouterr().out
    for absent in (f"{GPU} (defaults grid)", f"{NATIVE} (main grid)", f"{BF16} (main grid)"):
        assert absent in printed
    written = [json.loads(x) for x in (tmp_path / "out" / "ari.jsonl").read_text().splitlines()]
    assert {x["comparison"] for x in written} == {"setting", "default-sets", "seeds"}
    assert not (tmp_path / "out" / "ari.jsonl.tmp").exists()
    assert da.main([*args, "--require-all"]) == 2


def test_main_grid_of_one_seed_and_one_data_set_has_no_seed_lines(tmp_path: Path) -> None:
    speed = [make_record(Cell(m, "cohere", *MAIN, 0, "main", None), tmp_path) for m in (CPU, NATIVE, GPU, BF16)]
    lines, absent = da.compute([], speed, tmp_path / "labels", datasets=("random", "cohere"), defaults_sizes=[SMALL],
                               defaults_seeds=(0, 1), main_sizes=[MAIN], main_seeds=(0,),
                               main_datasets=("cohere",))  # fmt: skip
    assert not [a for a in absent if a.endswith("(main grid)")]
    assert [(x["comparison"], x["data"], len(x["ari"])) for x in lines] == [("default-sets", "cohere", 1)] * 3
