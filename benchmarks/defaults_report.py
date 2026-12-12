# SPDX-FileCopyrightText: 2026-present ogaude <ogaude.code@proton.me>
#
# SPDX-License-Identifier: Apache-2.0

"""The report section that sets Haystack's defaults against emeans-core's, and the checks of its inputs."""

import json
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import report_notes as notes
from methods import METHODS, SETTINGS
from report_util import ABOVE_1E10, _num, _nxk, _span, _table, ari_records, source_digest
from run_grid import DEFAULTS_SEEDS, defaults_grid

EMEANS_METHODS = tuple(name for name, spec in METHODS.items() if spec.engine == "e-means")
CPU = "emeans-cpu"
GPU_METHODS = tuple(m for m in EMEANS_METHODS if METHODS[m].device == "gpu")
TRITON_BF16 = "emeans-gpu-triton-bf16"
NATIVE_FP32 = "emeans-gpu-native-fp32"
HAYSTACK = "haystack"
CORE = "core"
PASSES = "p20-sample"  # what emeans-haystack 0.2.0 runs by default at n x k up to 1e7
CORE_GPU_THRESHOLD = 1e6  # emeans-core picks the GPU from this n x k on
SMALL_WORK = 1e7  # emeans-core's own defaults change above this n x k
MIN_SMALL_SEEDS = len(DEFAULTS_SEEDS)
SETTING_ORDER = tuple(SETTINGS)
KINDS = ("defaults", "main")
HEADING = "## Defaults: Haystack vs emeans-core"

Key = tuple[str, int, int, str, str, str | None, str]  # data, n, k, kind, method, setting, timing


@dataclass(frozen=True)
class DefaultsRow:
    """Median and range over seeds of one (data, n, k, kind, method, setting, timing) group of ok records."""

    data: str
    n: int
    k: int
    kind: str
    method: str
    setting: str | None
    timing: str
    seconds: float
    seconds_min: float
    seconds_max: float
    transfer_s: float
    objective: float
    objective_min: float
    objective_max: float
    passes_used: float | None
    init_used: str | None
    train_seconds: float | None
    assign_seconds: float | None
    n_seeds: int
    objectives: dict[int, float]

    @property
    def end_to_end(self) -> float:
        """Seconds including the host-to-device transfer."""
        return self.seconds + self.transfer_s

    @property
    def n_x_k(self) -> int:
        """Rows times clusters."""
        return self.n * self.k


def _median_or_none(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def aggregate_defaults(records: Iterable[dict[str, Any]]) -> list[DefaultsRow]:
    """
    Group the ok e-means records of the defaults grid and of the main grid over seeds.

    :param records: Records as written by `run_grid` (defaults records and speed records mixed is fine).
    :returns: One row per (data, n, k, kind, method, setting, timing); settings, methods and timings are never mixed.
    """
    groups: dict[Key, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        if r.get("status") != "ok" or r.get("engine") != "e-means" or r.get("kind") not in KINDS:
            continue
        if r.get("seconds") is None or r.get("objective") is None:
            continue
        groups[(r["data"], r["n"], r["k"], r["kind"], r["method"], r.get("setting"), r["timing"])].append(r)
    rows = []
    for key, recs in groups.items():
        seconds = [float(r["seconds"]) for r in recs]
        objective = [float(r["objective"]) for r in recs]
        used = [float(r["passes_used"]) for r in recs if r.get("passes_used") is not None]
        init = Counter(r["init_used"] for r in recs if r.get("init_used"))
        train = [float(r["train_seconds"]) for r in recs if r.get("train_seconds") is not None]
        assign = [float(r["assign_seconds"]) for r in recs if r.get("assign_seconds") is not None]
        rows.append(
            DefaultsRow(
                *key,
                seconds=statistics.median(seconds),
                seconds_min=min(seconds),
                seconds_max=max(seconds),
                transfer_s=statistics.median([float(r.get("transfer_s") or 0.0) for r in recs]),
                objective=statistics.median(objective),
                objective_min=min(objective),
                objective_max=max(objective),
                passes_used=_median_or_none(used),
                init_used=init.most_common(1)[0][0] if init else None,
                train_seconds=_median_or_none(train),
                assign_seconds=_median_or_none(assign),
                n_seeds=len(recs),
                objectives={int(r["seed"]): float(r["objective"]) for r in recs},
            )
        )
    rows.sort(key=lambda r: (r.data, r.n, r.k, r.kind, r.method, r.setting or "", r.timing))
    return rows


Index = dict[Key, DefaultsRow]


def _index(rows: Iterable[DefaultsRow]) -> Index:
    return {(r.data, r.n, r.k, r.kind, r.method, r.setting, r.timing): r for r in rows}


def _data_order(names: Iterable[str]) -> list[str]:
    return sorted(set(names), key=lambda d: (d != "cohere", d))


def _label(n: int, k: int) -> str:
    return f"{n} x {k}"


def _time(row: DefaultsRow | None) -> str:
    """Median [min-max] end-to-end seconds; "-" when the row is missing."""
    if row is None:
        return "-"
    return _span(row.end_to_end, row.seconds_min + row.transfer_s, row.seconds_max + row.transfer_s)


def _objective(row: DefaultsRow | None) -> str:
    return "-" if row is None else _span(row.objective, row.objective_min, row.objective_max)


def _passes(row: DefaultsRow | None) -> str:
    return "-" if row is None or row.passes_used is None else f"{row.passes_used:g}"


def _changes(row: DefaultsRow, reference: DefaultsRow) -> list[float]:
    """Per-seed change of the objective in percent against the reference row of the same seeds."""
    return [
        (row.objectives[s] - ref) / ref * 100
        for s, ref in reference.objectives.items()
        if s in row.objectives and ref != 0
    ]


def _signed(value: float) -> str:
    return f"{value:+.2f}"


def _change(row: DefaultsRow | None, reference: DefaultsRow | None) -> str:
    """Median of the per-seed changes in percent, with its range; "-" without both rows."""
    if row is None or reference is None or row is reference:
        return "-"
    values = _changes(row, reference)
    if not values:
        return "-"
    return f"{_signed(statistics.median(values))} [{_signed(min(values))} to {_signed(max(values))}]"


def _worse(row: DefaultsRow | None, reference: DefaultsRow | None) -> str:
    """Seeds whose objective is higher than the reference's for the same seed, as `k/n`."""
    if row is None or reference is None or row is reference:
        return "-"
    paired = [s for s in row.objectives if s in reference.objectives]
    if not paired:
        return "-"
    return f"{sum(1 for s in paired if row.objectives[s] > reference.objectives[s])}/{len(paired)}"


def _factor(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator <= 0:
        return None
    return numerator / denominator


def _times(value: float | None) -> str:
    return "-" if value is None else f"x{value:.2f}"


def _sec(value: float | None) -> str:
    return "-" if value is None else _num(value)


# --- ARI lookup -------------------------------------------------------------------------------------------------

Side = tuple[str, str | None]
AriKey = tuple[str, str, int, int, Side, Side]


def load_ari(path: Path) -> list[dict[str, Any]]:
    """
    Read the lines `defaults_ari.py` wrote; a missing file has none and malformed lines are ignored.

    :param path: The ARI file.
    :returns: The parsed lines.
    """
    if not path.is_file():
        return []
    out = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            sys.stderr.write(f"{path}:{number}: malformed line ignored\n")
            continue
        if isinstance(parsed, dict):
            out.append(parsed)
    return out


class _Ari:
    def __init__(self, lines: Iterable[dict[str, Any]]) -> None:
        self.lines: dict[AriKey, dict[str, Any]] = {}
        for line in lines:
            if "ari_median" not in line:
                continue
            key = (
                line["comparison"], line["data"], line["n"], line["k"],
                (line["method_a"], line["setting_a"]), (line["method_b"], line["setting_b"]),
            )  # fmt: skip
            self.lines[key] = line

    def get(self, comparisons: Sequence[str], data: str, n: int, k: int, a: Side, b: Side) -> str:
        for comparison in comparisons:
            for x, y in ((a, b), (b, a)):
                line = self.lines.get((comparison, data, n, k, x, y))
                if line is not None:
                    return f"{line['ari_median']:.3f} [{line['ari_min']:.3f}-{line['ari_max']:.3f}]"
        return "-"

    def seeds(self, data: str, n: int, k: int, side: Side) -> str:
        return self.get(("seeds",), data, n, k, side, side)


# --- the section -------------------------------------------------------------------------------------------------


def _default_gpu(rows: Iterable[DefaultsRow]) -> str:
    """The GPU engine the package uses by default: Triton bf16 where emeans-rocm ran, native fp32 otherwise."""
    return TRITON_BF16 if any(r.method == TRITON_BF16 for r in rows) else NATIVE_FP32


def _picks(n: int, k: int, default_gpu: str) -> tuple[str, str]:
    """The method the Haystack set and the emeans-core set use at this size."""
    work = n * k
    haystack = default_gpu if work >= ABOVE_1E10 else CPU
    core = default_gpu if work >= CORE_GPU_THRESHOLD else CPU
    return haystack, core


def _existing_pairs(rows: Iterable[DefaultsRow]) -> list[tuple[str, int, int]]:
    return sorted({(r.data, r.n, r.k) for r in rows if r.kind == "main"}, key=lambda c: (_order_key(c[0]), c[1], c[2]))


def _order_key(data: str) -> tuple[bool, str]:
    return (data != "cohere", data)


def _intro(rows: list[DefaultsRow], pairs: list[tuple[str, int, int]], default_gpu: str) -> list[str]:
    sizes = sorted({(n, k) for _d, n, k in pairs})
    below = [s for s in sizes if s[0] * s[1] < ABOVE_1E10]
    above = [s for s in sizes if s[0] * s[1] >= ABOVE_1E10]
    small = sorted({(r.n, r.k) for r in rows if r.kind == "defaults"})
    small_seeds = max((r.n_seeds for r in rows if r.kind == "defaults"), default=0)
    out = [
        HEADING,
        "",
        (
            "Two default sets are compared. The Haystack set is what `EmeansFitter` and the clusterer did without "
            "options up to 0.1.3: 5 passes, seeding by sampling rows, and the GPU only when n x k is at least "
            f"`gpu_threshold` = 1e10. The emeans-core set is what `emeans_core` does with its own defaults: "
            '`nepochs=None` and `init="auto"`, which is 20 passes with k-means++ seeding when n x k is at most '
            "1e7 and 5 passes with sampled seeding above it, and the GPU from n x k = "
            '1e6. `precision="auto"` is kept in both sets, so the default GPU path is '
            f"`{default_gpu}`."
        ),
        "",
    ]
    if sizes:
        out += [
            (
                f"At the existing sizes ({len(sizes)} (n, k) pairs, n x k from {_nxk(*min(sizes, key=_work))} to "
                f"{_nxk(*max(sizes, key=_work))}) both sets run 5 passes with sampled seeding, so they differ only "
                f"in the device: Haystack uses the CPU for {len(below)} of the {len(sizes)} pairs and the GPU for "
                f"the {len(above)} at or above 1e10; emeans-core uses the GPU for all of them."
            ),
            "",
        ]
    if small:
        out += [
            (
                f"At the small sizes ({', '.join(_label(n, k) for n, k in small)}; up to {small_seeds} seeds) "
                "every setting is run with its own seeding. Four settings are measured: `haystack` (5 passes, "
                "sample), `p20-sample` (20 passes, sample), `p5-kpp` (5 passes, k-means++) and `core` (the "
                "emeans-core defaults). The three differences from `haystack` separate the effect of the passes, "
                "of the seeding and of both."
            ),
            "",
        ]
    return out


def _sci(value: float) -> str:
    return f"{value:.1e}".replace("e+0", "e").replace("e+", "e")


def _work(size: tuple[int, int]) -> int:
    return size[0] * size[1]


def _few_seeds(rows: list[DefaultsRow]) -> str:
    """Say so when the existing sizes were run with one seed: there is no spread and no ARI between seeds."""
    main = [r for r in rows if r.kind == "main"]
    if not main or max(r.n_seeds for r in main) > 1:
        return ""
    data = ", ".join(sorted({r.data for r in main}))
    return f" These rows are the spot check ({data} only, one seed), so they show no spread and no ARI between seeds."


def _existing_table(rows: list[DefaultsRow], idx: Index, ari: _Ari, default_gpu: str) -> list[str]:
    pairs = _existing_pairs(rows)
    if not pairs:
        return []
    header = [
        "data", "n x k", "n x k value", "method", "used by", "passes", "objective", "change vs Haystack set (%)",
        "cold s", "warm s", "ARI vs CPU run", "ARI between seeds",
    ]  # fmt: skip
    body = []
    notes_out = []
    for data, n, k in pairs:
        hay, core = _picks(n, k, default_gpu)
        reference = idx.get((data, n, k, "main", hay, None, "cold"))
        for method in EMEANS_METHODS:
            cold = idx.get((data, n, k, "main", method, None, "cold"))
            warm = idx.get((data, n, k, "main", method, None, "warm"))
            if cold is None and warm is None:
                continue
            users = [name for name, pick in (("Haystack", hay), ("emeans-core", core)) if pick == method]
            used = " and ".join(users) if users else "-"
            if len(users) == 2:  # noqa: PLR2004
                used = "both (same fit)"
            default = " (default GPU path)" if method == default_gpu else ""
            against = default_gpu if method == CPU else method
            ari_value = ari.get(("default-sets", "device"), data, n, k, (CPU, None), (against, None))
            body.append(
                [
                    data, _label(n, k), _nxk(n, k), f"`{method}`{default}", used, _passes(cold), _objective(cold),
                    _change(cold, reference), _time(cold), _time(warm), ari_value,
                    ari.seeds(data, n, k, (method, None)),
                ]
            )  # fmt: skip
        if n * k >= ABOVE_1E10:
            notes_out.append(f"{data} {_label(n, k)}")
    out = [
        "### Existing sizes",
        "",
        (
            "Objective and times are `median [min-max]` over seeds. GPU times are end to end (fit plus "
            "host-to-device copy). `ARI vs CPU run` is the ARI between the CPU fit and this fit of the same seed; "
            f"the CPU row shows it against `{default_gpu}`. `ARI between seeds` is the reference: the ARI between "
            f"two seeds of this method.{_few_seeds(rows)}"
        ),
        "",
    ]
    out += _table(header, body)
    if notes_out:
        out += [
            (
                "At n x k of 1e10 or more both default sets use the GPU and run the same fit; the rows marked "
                f"`both (same fit)` ({', '.join(notes_out)}) therefore show one comparison, not two."
            ),
            "",
        ]
    return out


def _small_rows(rows: list[DefaultsRow], data: str) -> list[tuple[int, int]]:
    return sorted({(r.n, r.k) for r in rows if r.kind == "defaults" and r.data == data})


def _small_tables(rows: list[DefaultsRow], idx: Index, ari: _Ari) -> list[str]:
    data_sets = _data_order(r.data for r in rows if r.kind == "defaults")
    if not data_sets:
        return []
    header = [
        "n x k", "method", "setting", "passes", "seeding", "objective", "change vs haystack (%)", "worse seeds",
        "cold s", "warm s", "training s without seeding", "ARI vs haystack", "ARI between seeds",
    ]  # fmt: skip
    out = [
        "### Small sizes",
        "",
        (
            "One table per data set. The change is the median of the per-seed changes against `haystack` with the "
            "same method and seed, with its range. `worse seeds` counts the seeds whose objective is higher than "
            "that of `haystack`. Times are `median [min-max]` seconds over seeds; GPU times include the "
            "host-to-device copy. The training time is the fit without k-means++ seeding."
        ),
        "",
    ]
    for data in data_sets:
        if data != "cohere":
            note = "Random data has no clusters: read it for speed, not for quality."
        else:
            note = "Cohere carries the conclusions; random data is beside it."
        out += [f"#### {data}", "", note, ""]
        body = []
        for n, k in _small_rows(rows, data):
            for method in EMEANS_METHODS:
                reference = idx.get((data, n, k, "defaults", method, HAYSTACK, "cold"))
                for setting in SETTING_ORDER:
                    cold = idx.get((data, n, k, "defaults", method, setting, "cold"))
                    warm = idx.get((data, n, k, "defaults", method, setting, "warm"))
                    if cold is None and warm is None:
                        continue
                    train = None if cold is None else cold.train_seconds
                    versus = (
                        "-"
                        if setting == HAYSTACK
                        else ari.get(("setting",), data, n, k, (method, setting), (method, HAYSTACK))
                    )
                    body.append(
                        [
                            _label(n, k), f"`{method}`", setting, _passes(cold),
                            "-" if cold is None or cold.init_used is None else cold.init_used, _objective(cold),
                            _change(cold, reference), _worse(cold, reference), _time(cold), _time(warm),
                            _sec(train), versus, ari.seeds(data, n, k, (method, setting)),
                        ]
                    )  # fmt: skip
        out += _table(header, body)
    return out


def _effects(rows: list[DefaultsRow], idx: Index) -> list[str]:
    data_sets = _data_order(r.data for r in rows if r.kind == "defaults")
    if not data_sets:
        return []
    header = [
        "data", "n x k", "method", "passes only: objective (%)", "passes only: warm time",
        "seeding only: objective (%)", "seeding only: warm time", "both: objective (%)", "both: warm time",
    ]  # fmt: skip
    body = []
    for data in data_sets:
        for n, k in _small_rows(rows, data):
            for method in EMEANS_METHODS:
                base_cold = idx.get((data, n, k, "defaults", method, HAYSTACK, "cold"))
                base_warm = idx.get((data, n, k, "defaults", method, HAYSTACK, "warm"))
                if base_cold is None:
                    continue
                cells = []
                for setting in ("p20-sample", "p5-kpp", CORE):
                    cold = idx.get((data, n, k, "defaults", method, setting, "cold"))
                    warm = idx.get((data, n, k, "defaults", method, setting, "warm"))
                    ratio = _factor(
                        None if warm is None else warm.seconds, None if base_warm is None else base_warm.seconds
                    )
                    cells += [_change(cold, base_cold), _times(ratio)]
                body.append([data, _label(n, k), f"`{method}`", *cells])
    return [
        "### The three effects",
        "",
        (
            "Each effect is measured against `haystack` with the same method: the passes only (`p20-sample`), the "
            "seeding only (`p5-kpp`) and both (`core`, which at these sizes is 20 passes with k-means++ where "
            "n x k is at most 1e7). The objective is the median per-seed change in percent (negative is better). "
            "The time is the factor of the warm median fit time (`seconds`, without copy or labelling) against "
            "`haystack`."
        ),
        "",
        *_table(header, body),
    ]


@dataclass(frozen=True)
class ThresholdRow:
    """CPU and GPU time of one (data, n, k, setting) group for one GPU engine."""

    data: str
    n: int
    k: int
    setting: str | None
    engine: str
    cpu_cold: DefaultsRow | None
    gpu_cold: DefaultsRow | None
    cpu_warm: DefaultsRow | None
    gpu_warm: DefaultsRow | None

    @property
    def cold_factor(self) -> float | None:
        """CPU over GPU end-to-end cold time."""
        return _factor(None if self.cpu_cold is None else self.cpu_cold.seconds, _e2e(self.gpu_cold))

    @property
    def warm_factor(self) -> float | None:
        """CPU over GPU end-to-end warm time."""
        return _factor(None if self.cpu_warm is None else self.cpu_warm.seconds, _e2e(self.gpu_warm))


def _e2e(row: DefaultsRow | None) -> float | None:
    return None if row is None else row.end_to_end


def threshold_rows(rows: list[DefaultsRow], idx: Index) -> list[ThresholdRow]:
    """
    Pair every GPU engine with the CPU fit of the same data, size and setting.

    :param rows: Aggregated rows.
    :param idx: The same rows by key.
    :returns: Rows sorted by n x k, then data, setting and engine; groups without a CPU row or a GPU row are left out.
    """
    groups = sorted({(r.data, r.n, r.k, r.kind, r.setting) for r in rows if r.method in GPU_METHODS})
    out = []
    for data, n, k, kind, setting in groups:
        if kind == "defaults" and setting not in (HAYSTACK, PASSES, CORE):
            continue
        for engine in GPU_METHODS:
            gpu_cold = idx.get((data, n, k, kind, engine, setting, "cold"))
            gpu_warm = idx.get((data, n, k, kind, engine, setting, "warm"))
            cpu_cold = idx.get((data, n, k, kind, CPU, setting, "cold"))
            cpu_warm = idx.get((data, n, k, kind, CPU, setting, "warm"))
            if (gpu_cold is None and gpu_warm is None) or (cpu_cold is None and cpu_warm is None):
                continue
            out.append(ThresholdRow(data, n, k, setting, engine, cpu_cold, gpu_cold, cpu_warm, gpu_warm))
    out.sort(key=lambda r: (r.n * r.k, _order_key(r.data), r.setting or "", GPU_METHODS.index(r.engine)))
    return out


def _from_where(rows: list[ThresholdRow], engine: str, timing: str) -> str:
    """State from which measured n x k on the engine beats the CPU at every measured group, or that none does."""
    by_work: dict[int, list[bool]] = defaultdict(list)
    for r in rows:
        factor = r.cold_factor if timing == "cold" else r.warm_factor
        if r.engine == engine and factor is not None:
            by_work[r.n * r.k].append(factor > 1)
    if not by_work:
        return "not measured"
    works = sorted(by_work)
    start = None
    for work in reversed(works):
        if not all(by_work[work]):
            break
        start = work
    if start is None:
        return f"not faster than the CPU at the largest measured n x k ({_sci(works[-1])})"
    if start == works[0]:
        return f"faster than the CPU at every measured n x k, from {_sci(start)}"
    slower = max(w for w in works if w < start)
    return f"faster than the CPU at every measured n x k from {_sci(start)}; not at {_sci(slower)}"


def _gap_sentence(rows: list[ThresholdRow]) -> str:
    works = sorted({r.n * r.k for r in rows})
    low = [w for w in works if w <= SMALL_WORK]
    high = [w for w in works if w > SMALL_WORK]
    if not low or not high:
        return ""
    return (
        f"Nothing was measured between n x k = {_sci(max(low))} and {_sci(min(high))}, so the threshold between them "
        "is not located by these runs."
    )


def _threshold(rows: list[DefaultsRow], idx: Index) -> list[str]:
    trows = threshold_rows(rows, idx)
    if not trows:
        return []
    header = [
        "n x k value", "data", "n x k", "setting", "GPU engine", "CPU cold s", "GPU cold s (end to end)",
        "cold CPU/GPU", "CPU warm s", "GPU warm s (end to end)", "warm CPU/GPU", "labelling CPU s", "labelling GPU s",
    ]  # fmt: skip
    body = []
    for r in trows:
        cpu_warm, gpu_warm = r.cpu_warm, r.gpu_warm
        body.append(
            [
                _nxk(r.n, r.k), r.data, _label(r.n, r.k), r.setting or "(main grid)", f"`{r.engine}`",
                _time(r.cpu_cold), _time(r.gpu_cold), _times(r.cold_factor),
                _time(cpu_warm), _time(gpu_warm), _times(r.warm_factor),
                _sec(None if cpu_warm is None else cpu_warm.assign_seconds),
                _sec(None if gpu_warm is None else gpu_warm.assign_seconds),
            ]
        )  # fmt: skip
    out = [
        "### Where the GPU starts to pay",
        "",
        (
            "Rows are sorted by n x k. CPU and GPU are the same setting of the same data and size; the small sizes "
            "are shown with the `haystack`, the `p20-sample` and the `core` setting, the existing sizes with the "
            "grid's own defaults. GPU times include the host-to-device copy. The labelling columns are the time of "
            "assigning every row to its centroid after the fit, which is what the clusterer's own `gpu_threshold` is "
            "about."
        ),
        "",
        *_table(header, body),
    ]
    # What a fit without options runs since 0.2.0: 20 passes at the small sizes, the main grid's 5 passes above them.
    shipped = [r for r in trows if r.setting in (PASSES, None)]
    if shipped:
        out.append("With the defaults of emeans-haystack 0.2.0 (`p20-sample` at the small sizes, the main grid above):")
        out.append("")
    for engine in dict.fromkeys(r.engine for r in shipped):
        out.append(
            f"- `{engine}`: warm, {_from_where(shipped, engine, 'warm')}. Cold, {_from_where(shipped, engine, 'cold')}."
        )
    gap = _gap_sentence(trows)
    only = "One AMD RX 9060 XT is the only GPU measured; no other GPU was tested."
    out += ["", *([gap] if gap else []), "", only, ""]
    return out


def _notes_section(rows: list[DefaultsRow]) -> list[str]:
    seeds_small = max((r.n_seeds for r in rows if r.kind == "defaults"), default=0)
    seeds_main = max((r.n_seeds for r in rows if r.kind == "main"), default=0)
    return [
        "### Notes",
        "",
        "- Random data has no clusters, so the conclusions come from Cohere; random data is for speed.",
        (
            f"- The seeds ({seeds_small} at the small sizes, {seeds_main} at the existing ones) change the fit, not "
            "the data: each size uses one fixed data sample."
            if seeds_main
            else f"- The seeds ({seeds_small} at the small sizes) change the fit, not the data: each size uses one "
            "fixed data sample."
        ),
        (
            "- With the same seed, sampling and k-means++ do not start from the same rows, and the CPU and the GPU "
            "may sample different rows."
        ),
        "- GPU fits are not bit-reproducible: the same seed on the GPU can give another fit.",
        f"- {notes.WARM_COPY_NOTE}",
        (
            "- No import is timed at the small sizes. At the existing sizes the CPU methods are timed with their "
            "imports, and the GPU methods without the import of PyTorch, so cold times of the two parts are not "
            "comparable with each other."
        ),
        "- CPU fits at 1000 x 32 are single-threaded in emeans-core.",
        "- One AMD RX 9060 XT is the only GPU measured.",
        "",
    ]


def defaults_section(
    defaults: Sequence[dict[str, Any]], speed: Sequence[dict[str, Any]], ari: Sequence[dict[str, Any]]
) -> list[str]:
    """
    Render the section that sets Haystack's defaults against emeans-core's.

    :param defaults: Records of the defaults grid.
    :param speed: Records of the main speed grid; only its e-means `main` records are used.
    :param ari: Lines of the ARI file; without them the ARI columns show "-".
    :returns: Markdown lines.
    """
    rows = aggregate_defaults([*defaults, *(r for r in speed if r.get("kind") == "main")])
    idx = _index(rows)
    lookup = _Ari(ari)
    default_gpu = _default_gpu(rows)
    pairs = _existing_pairs(rows)
    out: list[str] = []
    if notes.DEFAULTS_DECISION:
        out += [HEADING, "", notes.DEFAULTS_DECISION, ""]
        intro = _intro(rows, pairs, default_gpu)[2:]
    else:
        intro = _intro(rows, pairs, default_gpu)
    out += intro
    out += _existing_table(rows, idx, lookup, default_gpu)
    out += _small_tables(rows, idx, lookup)
    out += _effects(rows, idx)
    out += _threshold(rows, idx)
    out += _notes_section(rows)
    return out


def defaults_cuts(
    defaults: Sequence[dict[str, Any]], speed: Sequence[dict[str, Any]] = ()
) -> tuple[tuple[str, str, str], ...]:
    """
    Describe the cuts of the defaults grid, with numbers from the records.

    :param defaults: Records of the defaults grid.
    :param speed: Records of the main speed grid, which fill the sizes between the small ones and the large ones.
    :returns: Rows of the cuts table (cut, reason, what it hides); empty without defaults records.
    """
    rows = aggregate_defaults([*defaults, *(r for r in speed if r.get("kind") == "main")])
    small = sorted({(r.n, r.k) for r in rows if r.kind == "defaults"})
    if not small:
        return ()
    gap = _gap_sentence(threshold_rows(rows, _index(rows)))
    seeds = max(r.n_seeds for r in rows if r.kind == "defaults")
    passes = sorted({r.passes_used for r in rows if r.kind == "defaults" and r.passes_used is not None})
    return (
        (
            "No Lloyd baselines at the small sizes (`faiss-lloyd`, `sklearn-lloyd`)",
            (
                "the question is Haystack's defaults up to 0.1.3 against emeans-core's, both e-means; a Lloyd fit has "
                "no setting"
            ),
            "e-means against Lloyd at 1000 x 32 to 100k x 100",
        ),
        (
            f"Four small sizes only ({', '.join(_label(n, k) for n, k in small)}), up to {seeds} seeds",
            "cost; all are at or below n x k 1e7, where emeans-core's own defaults differ from Haystack's up to 0.1.3",
            gap or "sizes between the small and the existing ones",
        ),
        (
            "One fixed data sample per size; the seeds change the fit, not the data",
            "the real 100k set is a fixed subset of the Cohere rows and random data is generated per size",
            "spread over other samples of the same data",
        ),
        (
            "Passes other than 5 and 20 are not measured at the small sizes (passes seen: "
            + ", ".join(f"{p:g}" for p in passes)
            + ")",
            "the four settings separate passes, seeding and both; more passes would multiply the cost",
            "other pass counts at these sizes (the pass sweep is a separate section)",
        ),
        (
            "20 passes and k-means++ are not measured at the existing sizes",
            "emeans-core uses them only at n x k of 1e7 or less; the existing sizes are all above 1e8",
            "nothing at the existing sizes: there both default sets run 5 passes with sampled seeding",
        ),
    )


# --- checks ------------------------------------------------------------------------------------------------------


def check_defaults(records: list[dict[str, Any]], methods: Iterable[str], datasets: Iterable[str]) -> list[str]:
    """
    Check the defaults records for completeness.

    :param records: Records of the defaults grid.
    :param methods: The e-means methods the grid should have run.
    :param datasets: The data sets the grid should have run.
    :returns: A line for each missing record and each small-size cell that ran with fewer than 10
        ok seeds, zero included; empty when complete.
    """
    have = {r.get("key") for r in records}
    problems = []
    for cell in defaults_grid(list(methods), list(datasets)):
        for timing in ("cold", "warm"):
            if f"{cell.key}|{timing}" not in have:
                problems.append(f"missing {timing} defaults record: {cell.key}")
    ok_seeds: dict[tuple[str, str, int, int, str | None], set[int]] = defaultdict(set)
    for r in records:
        if r.get("status") == "ok" and r.get("timing") == "cold" and r.get("kind") == "defaults":
            ok_seeds[(r["method"], r["data"], r["n"], r["k"], r.get("setting"))].add(r["seed"])
            continue
        if r.get("timing") == "cold" and r.get("kind") == "defaults":
            ok_seeds.setdefault((r["method"], r["data"], r["n"], r["k"], r.get("setting")), set())  # no ok seed yet
    for key, seeds in sorted(ok_seeds.items(), key=lambda kv: str(kv[0])):
        if len(seeds) < MIN_SMALL_SEEDS:
            problems.append(f"fewer than {MIN_SMALL_SEEDS} seeds ({len(seeds)}) for ok defaults cell: {key}")
    return problems


def check_ari(
    ari: Sequence[dict[str, Any]], defaults: Sequence[dict[str, Any]], speed: Sequence[dict[str, Any]]
) -> list[str]:
    """
    Check that the ARI file was computed from the records at hand, whatever the file dates are.

    :param ari: Lines of the ARI file; empty when the file is absent.
    :param defaults: Records of the defaults grid.
    :param speed: Records of the main speed grid.
    :returns: Problems; "missing" when the file is absent, empty or without `sources`, "stale" when the digest of its
        records differs from the digest of the current ones.
    """
    if not ari:
        return ["missing ARI records: results/defaults-ari.jsonl is absent or empty (run defaults_ari.py)"]
    without = sum(1 for line in ari if not isinstance(line.get("sources"), dict))
    if without:
        return [f"missing sources in {without} of {len(ari)} ARI lines (run defaults_ari.py again)"]
    current = source_digest(ari_records(defaults, speed))
    seen = {json.dumps(line["sources"], sort_keys=True): line["sources"] for line in ari}
    problems = []
    for sources in seen.values():
        if sources != current:
            problems.append(
                f"stale ARI file: computed from {sources.get('records')} records, the current records "
                f"are {current['records']} with another content digest (run defaults_ari.py again)"
                if sources.get("records") == current["records"]
                else f"stale ARI file: computed from {sources.get('records')} records, the current records "
                f"are {current['records']} (run defaults_ari.py again)"
            )
    return problems
