# SPDX-FileCopyrightText: 2026-present ogaude <ogaude.code@proton.me>
#
# SPDX-License-Identifier: Apache-2.0

"""
ARI between the settings, the devices and the default sets of e-means, with the ARI between seeds as reference.

Reads the e-means records of `results/defaults.jsonl` and `results/speed.jsonl` and the label files the scorer saved
next to them, and writes one JSON line per comparison to `results/defaults-ari.jsonl`. Every line carries the digest of
the records it was computed from, so the file can be told apart from one computed from other records.
"""

import json
import os
import statistics
import sys
from argparse import ArgumentParser
from collections.abc import Sequence
from itertools import combinations
from pathlib import Path
from typing import Any, NoReturn

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from sklearn.metrics import adjusted_rand_score

from data import DATASETS
from methods import METHODS
from report_util import ABOVE_1E10, _table, ari_records, load_records, source_digest
from run_grid import DEFAULTS_SEEDS, DEFAULTS_SIZES, KS, METHOD_NS, NS, SEEDS, Cell, defaults_grid, labels_path

BENCH_DIR = Path(__file__).resolve().parent
SCHEMA = 1
EXPECTED_CORE = "0.2.6"
EXPECTED_ROCM = "emeans-rocm 0.2.16"
# The device emeans-core picks for itself from `n * k` (GPU at or above this), against the Haystack component's
# `gpu_threshold` of 1e10 (`ABOVE_1E10`): at the same settings the two default sets differ in device.
CORE_GPU_THRESHOLD = 1e6
CPU = "emeans-cpu"
GPU_METHODS = tuple(m for m, spec in METHODS.items() if spec.engine == "e-means" and spec.device == "gpu")
EMEANS_METHODS = (CPU, *GPU_METHODS)
SETTING_PAIRS = (
    ("p20-sample", "haystack"),
    ("p5-kpp", "haystack"),
    ("core", "haystack"),
    ("p20-sample", "core"),
    ("p5-kpp", "core"),
)
HAYSTACK = "haystack"
CORE = "core"
DATASET_NAMES = tuple(DATASETS)
MAIN_SIZES = tuple((n, k) for n in NS for k in KS)

Key = tuple[str, int, int, str, str | None, int]  # data, n, k, method, setting, seed
Side = tuple[str, str | None]  # method, setting


def _fail(message: str) -> NoReturn:
    sys.stderr.write(message + "\n")
    raise SystemExit(2)


def check_versions(records: Sequence[dict[str, Any]], core: str, rocm: str) -> None:
    """
    Refuse records of another engine version.

    :param records: The selected e-means records.
    :param core: The emeans-core version every record must carry.
    :param rocm: The `emeans_source` label every emeans-rocm (Triton) record must carry.
    :raises SystemExit: With code 2 on the first record with another or a missing emeans-core version, or a Triton
        record from another emeans-rocm version.
    """
    for record in records:
        versions = record.get("versions") or {}
        if versions.get("emeans_core") != core:
            _fail(f"{record.get('key')}: emeans_core is {versions.get('emeans_core')!r}, expected {core!r}")
        source = versions.get("emeans_source")
        triton = "triton" in str(record.get("method"))
        if (triton or str(source).startswith("emeans-rocm")) and source != rocm:
            _fail(f"{record.get('key')}: emeans_source is {source!r}, expected {rocm!r}")


class LabelStore:
    """Loads the label file of a record on demand; `clear` frees them between groups of cells."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self._cache: dict[str, np.ndarray] = {}

    def path(self, record: dict[str, Any]) -> Path:
        """Return the label file of a record, named by `run_grid.labels_path` from the cell the record belongs to."""
        cell = Cell(
            record["method"], record["data"], record["n"], record["k"], record["seed"], record["kind"],
            record.get("passes_requested"), record.get("setting"),
        )  # fmt: skip
        if f"{cell.key}|cold" != record["key"]:
            _fail(f"{record['key']}: key does not match the cell it describes ({cell.key})")
        return self.directory / labels_path(Path(), cell).name

    def get(self, record: dict[str, Any]) -> np.ndarray:
        """
        Return the labels of a record.

        :raises SystemExit: With code 2 when the file is missing, unreadable or does not hold `n` labels.
        """
        path = self.path(record)
        name = str(path)
        if name not in self._cache:
            if not path.is_file():
                _fail(f"{record['key']}: label file {path} is missing")
            try:
                labels = np.load(path, allow_pickle=False)
            except (OSError, ValueError) as exc:
                _fail(f"{path}: cannot read labels: {exc}")
            if labels.ndim != 1 or len(labels) != record["n"]:
                _fail(f"{path}: holds {labels.shape} labels, expected ({record['n']},)")
            self._cache[name] = labels
        return self._cache[name]

    def clear(self) -> None:
        """Forget the loaded labels."""
        self._cache.clear()


def _index(records: Sequence[dict[str, Any]], kind: str) -> dict[Key, dict[str, Any]]:
    return {
        (r["data"], r["n"], r["k"], r["method"], r.get("setting"), r["seed"]): r
        for r in records
        if r.get("kind") == kind
    }


def _present(index: dict[Key, dict[str, Any]], expected: Sequence[Cell]) -> bool:
    return bool(expected) and all((c.data, c.n, c.k, c.method, c.setting, c.seed) in index for c in expected)


def _main_cells(
    method: str, datasets: Sequence[str], sizes: Sequence[tuple[int, int]], seeds: Sequence[int]
) -> list[Cell]:
    ns = METHOD_NS.get(method)
    return [
        Cell(method, d, n, k, s, "main", None)
        for d in datasets
        for n, k in sizes
        if ns is None or n in ns
        for s in seeds
    ]


def _line(
    comparison: str,
    group: tuple[str, int, int],
    a: Side,
    b: Side,
    seeds: Sequence[Any],
    ari: Sequence[float],
    extra: dict[str, Any],
) -> dict[str, Any]:
    data, n, k = group
    values = [float(v) for v in ari]
    return {
        "schema": SCHEMA,
        "comparison": comparison,
        "data": data,
        "mode": "spherical" if DATASETS[data].spherical else "euclidean",
        "n": n,
        "k": k,
        "method_a": a[0],
        "setting_a": a[1],
        "method_b": b[0],
        "setting_b": b[1],
        "seeds": list(seeds),
        "ari": values,
        "ari_median": statistics.median(values),
        "ari_min": min(values),
        "ari_max": max(values),
        **extra,
    }


def _pair_lines(
    comparison: str,
    group: tuple[str, int, int],
    a: Side,
    b: Side,
    index: dict[Key, dict[str, Any]],
    labels: LabelStore,
    seeds: Sequence[int],
    extra: dict[str, Any],
) -> dict[str, Any]:
    data, n, k = group
    ari = [
        adjusted_rand_score(
            labels.get(index[(data, n, k, a[0], a[1], s)]), labels.get(index[(data, n, k, b[0], b[1], s)])
        )
        for s in seeds
    ]
    return _line(comparison, group, a, b, seeds, ari, extra)


def _seed_line(
    group: tuple[str, int, int],
    side: Side,
    index: dict[Key, dict[str, Any]],
    labels: LabelStore,
    seeds: Sequence[int],
    extra: dict[str, Any],
) -> dict[str, Any]:
    data, n, k = group
    pairs = list(combinations(seeds, 2))
    ari = [
        adjusted_rand_score(
            labels.get(index[(data, n, k, side[0], side[1], x)]), labels.get(index[(data, n, k, side[0], side[1], y)])
        )
        for x, y in pairs
    ]
    return _line("seeds", group, side, side, pairs, ari, extra)


def _small_group(
    group: tuple[str, int, int],
    present: Sequence[str],
    index: dict[Key, dict[str, Any]],
    labels: LabelStore,
    seeds: Sequence[int],
    extra: dict[str, Any],
) -> list[dict[str, Any]]:
    _data, n, k = group
    out: list[dict[str, Any]] = []
    gpus = [m for m in present if m in GPU_METHODS]
    for m in present:
        out += [_pair_lines("setting", group, (m, x), (m, y), index, labels, seeds, extra) for x, y in SETTING_PAIRS]
    if CPU in present:
        for g in gpus:
            settings = [s for pair in SETTING_PAIRS for s in pair]
            out += [
                _pair_lines("device", group, (CPU, s), (g, s), index, labels, seeds, extra)
                for s in dict.fromkeys(settings)
            ]
        if n * k < CORE_GPU_THRESHOLD:
            out.append(_pair_lines("default-sets", group, (CPU, HAYSTACK), (CPU, CORE), index, labels, seeds, extra))
        out += [
            _pair_lines("default-sets", group, (CPU, HAYSTACK), (g, CORE), index, labels, seeds, extra)
            for g in gpus
            if n * k >= CORE_GPU_THRESHOLD
        ]
    for m in present:
        for setting in dict.fromkeys(s for pair in SETTING_PAIRS for s in pair):
            out.append(_seed_line(group, (m, setting), index, labels, seeds, extra))
    return out


def _main_group(
    group: tuple[str, int, int],
    present: Sequence[str],
    index: dict[Key, dict[str, Any]],
    labels: LabelStore,
    seeds: Sequence[int],
    extra: dict[str, Any],
) -> list[dict[str, Any]]:
    _data, n, k = group
    out: list[dict[str, Any]] = []
    if CPU in present:
        comparison = "default-sets" if n * k < ABOVE_1E10 else "device"
        out += [
            _pair_lines(comparison, group, (CPU, None), (g, None), index, labels, seeds, extra)
            for g in present
            if g in GPU_METHODS
        ]
    if len(seeds) > 1:
        out += [_seed_line(group, (m, None), index, labels, seeds, extra) for m in present]
    return out


def compute(
    defaults: Sequence[dict[str, Any]],
    speed: Sequence[dict[str, Any]],
    labels_dir: Path,
    *,
    emeans_core: str = EXPECTED_CORE,
    emeans_rocm: str = EXPECTED_ROCM,
    datasets: Sequence[str] = DATASET_NAMES,
    defaults_sizes: Sequence[tuple[int, int]] = DEFAULTS_SIZES,
    defaults_seeds: Sequence[int] = DEFAULTS_SEEDS,
    main_sizes: Sequence[tuple[int, int]] = MAIN_SIZES,
    main_seeds: Sequence[int] = SEEDS,
    main_datasets: Sequence[str] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """
    Compute every ARI comparison the records allow.

    :param defaults: Records of the defaults grid.
    :param speed: Records of the main speed grid.
    :param labels_dir: Folder of the label files.
    :param emeans_core: The emeans-core version the records must carry.
    :param emeans_rocm: The emeans-rocm `emeans_source` label the Triton records must carry.
    :param datasets: Data sets of both grids.
    :param defaults_sizes: `(n, k)` pairs of the defaults grid.
    :param defaults_seeds: Seeds of the defaults grid.
    :param main_sizes: `(n, k)` pairs of the main grid.
    :param main_seeds: Seeds of the main grid; with one seed there is no ARI between seeds.
    :param main_datasets: Data sets of the main grid, when it covers fewer than `datasets`.
    :returns: The lines to write and the methods left out because not all their cells have a record.
    :raises SystemExit: With code 2 for records of another engine version, a missing or wrong label file, or no record.
    """
    selected = ari_records(defaults, speed)
    if not selected:
        _fail("no e-means records to compare")
    check_versions(selected, emeans_core, emeans_rocm)
    extra = {"emeans_core": emeans_core, "sources": source_digest(selected)}
    labels = LabelStore(labels_dir)
    small_index = _index(selected, "defaults")
    main_index = _index(selected, "main")
    absent: list[str] = []
    main_data = datasets if main_datasets is None else main_datasets
    small_present = []
    main_present = []
    for m in EMEANS_METHODS:
        if _present(small_index, defaults_grid([m], datasets, defaults_seeds, defaults_sizes)):
            small_present.append(m)
        else:
            absent.append(f"{m} (defaults grid)")
        cells = _main_cells(m, main_data, main_sizes, main_seeds)
        if _present(main_index, cells):
            main_present.append(m)
        else:
            absent.append(f"{m} (main grid)")
    lines: list[dict[str, Any]] = []
    for data in datasets:
        for n, k in defaults_sizes:
            lines += _small_group((data, n, k), small_present, small_index, labels, defaults_seeds, extra)
            labels.clear()
        for n, k in main_sizes if data in main_data else ():
            lines += _main_group((data, n, k), main_present, main_index, labels, main_seeds, extra)
            labels.clear()
    return lines, absent


def _side(method: str, setting: str | None) -> str:
    return method if setting is None else f"{method} {setting}"


def _resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else BENCH_DIR / p


def _write(path: Path, lines: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    os.replace(temporary, path)


def _summary(lines: Sequence[dict[str, Any]]) -> list[str]:
    header = ["comparison", "data", "n", "k", "a", "b", "pairs", "median ARI", "min", "max"]
    body = [
        [
            line["comparison"], line["data"], str(line["n"]), str(line["k"]),
            _side(line["method_a"], line["setting_a"]), _side(line["method_b"], line["setting_b"]),
            str(len(line["ari"])), f"{line['ari_median']:.4f}", f"{line['ari_min']:.4f}", f"{line['ari_max']:.4f}",
        ]
        for line in lines
    ]  # fmt: skip
    return _table(header, body)


def main(argv: Sequence[str] | None = None) -> int:
    """Compute the comparisons, write the file and print the medians."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--defaults", default="results/defaults.jsonl")
    parser.add_argument("--speed", default="results/speed.jsonl")
    parser.add_argument("--labels", default="scratch/labels", help="folder of the label files saved by the scorer")
    parser.add_argument("--out", default="results/defaults-ari.jsonl")
    parser.add_argument("--main-data", nargs="+", default=None, help="data sets of the main grid (default: all)")
    parser.add_argument("--main-seeds", nargs="+", type=int, default=None, help="seeds of the main grid (default: all)")
    parser.add_argument("--require-all", action="store_true", help="exit with 2 when a method is left out")
    args = parser.parse_args(argv)
    paths = {name: _resolve(getattr(args, name)) for name in ("defaults", "speed")}
    for name, path in paths.items():
        if not path.is_file():
            sys.stderr.write(f"{path}: no {name} records\n")
            return 2
    lines, absent = compute(
        load_records(paths["defaults"]),
        load_records(paths["speed"]),
        _resolve(args.labels),
        datasets=DATASET_NAMES,
        defaults_sizes=DEFAULTS_SIZES,
        defaults_seeds=DEFAULTS_SEEDS,
        main_sizes=MAIN_SIZES,
        main_seeds=args.main_seeds or SEEDS,
        main_datasets=args.main_data,
    )
    out = _resolve(args.out)
    _write(out, lines)
    sys.stdout.write("\n".join(_summary(lines)) + "\n")
    sys.stdout.write(f"wrote {len(lines)} comparisons to {out}\n")
    if absent:
        sys.stdout.write("left out, not all cells have a record: " + ", ".join(absent) + "\n")
        if args.require_all:
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
