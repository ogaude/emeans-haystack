# SPDX-FileCopyrightText: 2026-present ogaude <ogaude.code@proton.me>
#
# SPDX-License-Identifier: Apache-2.0

"""Walk the benchmark grid: one fresh worker process per cell, resumable, with an explicit time cap."""

import argparse
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from datetime import time as day_time
from pathlib import Path
from typing import Any, Protocol

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import DATASETS, provenance
from methods import METHODS, SETTINGS

BENCH_DIR = Path(__file__).resolve().parent

NS = (100_000, 1_000_000)
KS = (1024, 4096, 16384, 65536)
SEEDS = (0, 1, 2)
SWEEP_PASSES = (1, 2, 5, 10, 25)
# Narrowed scope (owner, 2026-11-23): scikit-learn runs at 100k only. faiss is the Lloyd baseline at every size;
# scikit-learn at 1M would cost most of the CPU grid's 30-40 h for a reference point that adds little.
METHOD_NS: dict[str, tuple[int, ...]] = {"sklearn-lloyd": (100_000,)}
# (data, n, k): 1M x 16384 is above 1e10, so Lloyd gets sweep points there even when its full run is capped.
SWEEP_CELLS = (("random", 100_000, 4096), ("cohere", 100_000, 4096), ("cohere", 1_000_000, 16384))
DEFAULT_CAP_MIN = 60
WARM_MAX_S = 300
SKLEARN_EXPECTED_ITERS = 100
SKLEARN_METHODS = frozenset({"sklearn-lloyd"})
EXTRAPOLATION_FACTOR = 4
TAIL_CHARS = 500
DIM = 768
SCHEMA = 1
SMOKE_N = 10_000
SMOKE_K = 256
SMOKE_PASSES = (1, 2)
# Sizes of the defaults grid (n, k) at 768-d: all have n * k <= 1e7, where emeans-core's own defaults differ.
DEFAULTS_SIZES = ((1_000, 32), (10_000, 100), (10_000, 1_000), (100_000, 100))
DEFAULTS_SEEDS = tuple(range(10))
EXIT_WINDOW_CLOSED = 4
LABEL_KINDS = frozenset({"main", "defaults"})


@dataclass(frozen=True)
class Cell:
    """One unit of work: a method on a dataset at a size, seed and (optionally) a fixed pass count."""

    method: str
    data: str
    n: int
    k: int
    seed: int
    kind: str
    passes: float | None
    setting: str | None = None

    @property
    def mode(self) -> str:
        """Clustering mode of the dataset: `spherical` (cosine) or `euclidean`."""
        return "spherical" if DATASETS[self.data].spherical else "euclidean"

    @property
    def key(self) -> str:
        """Stable identity of the cell, used for resume."""
        passes = "default" if self.passes is None else f"{self.passes:g}"
        base = f"{self.method}|{self.data}|{self.n}|{self.k}|{self.mode}|{self.seed}|{self.kind}|{passes}"
        return base if self.setting is None else f"{base}|{self.setting}"

    @property
    def probe_key(self) -> str:
        """Identity of the one-pass probe of this cell (independent of the pass count)."""
        return f"{self.method}|{self.data}|{self.n}|{self.k}|{self.seed}"


class WorkerError(Exception):
    """A worker or scorer process exited with an error; the message is the stderr tail."""


class Runner(Protocol):
    """How a cell is probed, trained and scored (swapped for a fake in tests)."""

    def probe(self, cell: Cell) -> float:
        """Return the seconds one pass of this cell takes."""

    def train(self, cell: Cell, *, warm: bool) -> dict[str, Any]:
        """Train the cell in a fresh process and return the worker record."""

    def score(self, cell: Cell, centroids_path: str) -> dict[str, Any]:
        """Score saved centroids with the shared scorer."""


def _order(cells: list[Cell], datasets: Sequence[str], methods: Sequence[str]) -> list[Cell]:
    return sorted(
        cells,
        key=lambda c: (
            datasets.index(c.data),
            c.n,
            c.k,
            methods.index(c.method),
            c.seed,
            c.kind != "main",
            list(SETTINGS).index(c.setting) if c.setting is not None else -1,
            c.passes or 0,
        ),
    )


def full_grid(methods: Sequence[str], datasets: Sequence[str], seeds: Sequence[int] = SEEDS) -> list[Cell]:
    """
    Build the full grid: main cells plus the pass-sweep cells, minus the sizes ``METHOD_NS`` leaves out.

    :param methods: Method names.
    :param datasets: Dataset names (those not registered are left out of the sweep, never invented).
    :param seeds: Seeds per cell.
    :returns: Cells ordered by dataset, n, k, then method and seed, so cheap cells run first.
    """
    cells = [
        Cell(m, d, n, k, s, "main", None) for d in datasets for n in NS for k in KS for m in methods for s in seeds
    ]
    for data, n, k in SWEEP_CELLS:
        if data not in datasets:
            continue
        cells += [Cell(m, data, n, k, s, "sweep", float(p)) for m in methods for s in seeds for p in SWEEP_PASSES]
    cells = [c for c in cells if c.n in METHOD_NS.get(c.method, NS)]
    return _order(cells, list(datasets), list(methods))


def defaults_grid(
    methods: Sequence[str],
    datasets: Sequence[str],
    seeds: Sequence[int] = DEFAULTS_SEEDS,
    sizes: Sequence[tuple[int, int]] = DEFAULTS_SIZES,
    settings: Sequence[str] = tuple(SETTINGS),
) -> list[Cell]:
    """
    Build the defaults grid: every setting of the e-means methods at the small sizes.

    :param methods: Method names; Lloyd baselines are left out (they have no setting).
    :param datasets: Dataset names.
    :param seeds: Seeds per cell.
    :param sizes: `(n, k)` pairs.
    :param settings: Names from `SETTINGS`.
    :returns: Cells ordered by dataset, n, k, then method, seed and setting.
    """
    emeans = [m for m in methods if METHODS[m].engine == "e-means"]
    cells = [
        Cell(m, d, n, k, s, "defaults", SETTINGS[name].nepochs, name)
        for d in datasets
        for n, k in sizes
        for m in emeans
        for s in seeds
        for name in settings
    ]
    return _order(cells, list(datasets), list(methods))


def labels_path(scratch: Path, cell: Cell) -> Path:
    """Return where the scorer saves the labels of `cell`; the name comes from the cell key, so it is unique."""
    return scratch / "labels" / (cell.key.replace("|", "_") + ".npy")


def _wants_labels(cell: Cell) -> bool:
    return METHODS[cell.method].engine == "e-means" and cell.kind in LABEL_KINDS


def smoke_grid(methods: Sequence[str], datasets: Sequence[str]) -> list[Cell]:
    """
    Build the tiny CPU smoke grid.

    :param methods: Method names.
    :param datasets: Dataset names; the first one also gets the small pass sweep.
    :returns: One seed of a 10k x 256 cell, plus passes 1 and 2 on the first dataset.
    """
    cells = [Cell(m, d, SMOKE_N, SMOKE_K, 0, "main", None) for d in datasets for m in methods]
    cells += [Cell(m, datasets[0], SMOKE_N, SMOKE_K, 0, "sweep", float(p)) for m in methods for p in SMOKE_PASSES]
    return _order(cells, list(datasets), list(methods))


def _tail(text: str) -> str:
    return text.strip()[-TAIL_CHARS:]


class SubprocessRunner:
    """Run the worker and the scorer as separate fresh processes."""

    def __init__(self, scratch: Path, timeout_s: float | None) -> None:
        self.scratch = scratch
        self.timeout_s = timeout_s

    def _call(self, script: str, args: list[str]) -> dict[str, Any]:
        command = [sys.executable, "-I", str(BENCH_DIR / script), *args]
        # Argument list, no shell; every value comes from the registries or ints.
        done = subprocess.run(  # noqa: S603
            command, capture_output=True, text=True, timeout=self.timeout_s, check=False
        )
        if done.returncode != 0:
            raise WorkerError(_tail(done.stderr))
        lines = done.stdout.strip().splitlines()
        if not lines:
            raise WorkerError("no output: " + _tail(done.stderr))
        record: dict[str, Any] = json.loads(lines[-1])
        return record

    def _worker_args(self, cell: Cell, passes: float | None, warm: bool) -> list[str]:
        args = [
            "--method",
            cell.method,
            "--data",
            cell.data,
            "--n",
            str(cell.n),
            "--d",
            str(DIM),
            "--k",
            str(cell.k),
            "--seed",
            str(cell.seed),
            "--warm",
            "yes" if warm else "no",
            "--scratch",
            str(self.scratch),
        ]
        if cell.setting is not None:
            args += ["--setting", cell.setting]
        elif passes is not None:
            args += ["--passes", f"{passes:g}"]
        return args

    def probe(self, cell: Cell) -> float:
        """Return the cold seconds one pass of this cell takes, as measured inside the worker."""
        record = self._call("worker.py", self._worker_args(cell, 1.0, warm=False))
        Path(record["centroids_path"]).unlink(missing_ok=True)
        return float(record["cold_s"])

    def train(self, cell: Cell, *, warm: bool) -> dict[str, Any]:
        """Train the cell in a fresh process."""
        return self._call("worker.py", self._worker_args(cell, cell.passes, warm))

    def score(self, cell: Cell, centroids_path: str) -> dict[str, Any]:
        """Score saved centroids with the shared scorer."""
        args = ["--data", cell.data, "--n", str(cell.n), "--d", str(DIM), "--centroids", centroids_path]
        if _wants_labels(cell):
            args += ["--labels-out", str(labels_path(self.scratch, cell))]
        return self._call("score.py", args)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not path.exists():
        return out
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            sys.stderr.write(f"{path}:{number}: malformed line ignored\n")
    return out


def _append(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, default=str) + "\n" for r in records)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())


def _parses(line: bytes) -> bool:
    try:
        return isinstance(json.loads(line), dict)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return False


def malformed_lines(path: Path) -> list[int]:
    """
    Return the numbers of the lines of a JSONL file that are not whole records.

    :param path: The file; a missing file has none.
    :returns: 1-based line numbers: lines that do not parse, and a last line without its newline.
    """
    if not path.exists():
        return []
    parts = path.read_bytes().split(b"\n")
    bad = [number for number, line in enumerate(parts[:-1], start=1) if line.strip() and not _parses(line)]
    if parts[-1]:
        bad.append(len(parts))
    return bad


def _is_cold(line: bytes) -> bool:
    record = json.loads(line)
    return record.get("timing") == "cold" or str(record.get("key", "")).endswith("|cold")


def repair_tail(path: Path, scratch: Path) -> None:
    """
    Remove what a process killed during `_append` left at the end of a JSONL file.

    A last line without its newline or that does not parse is cut off, and so is a last cold record whose warm
    partner is missing (its cell runs again). The removed text is appended to `scratch/torn-lines.log`, and the
    shortened file replaces the old one through a temporary file in the same folder. A clean file is not rewritten.

    :param path: The JSONL file.
    :param scratch: Folder of the log of removed lines.
    """
    if not path.exists():
        return
    parts = path.read_bytes().split(b"\n")
    lines = parts[:-1]
    removed: list[bytes] = []
    if parts[-1]:
        removed.append(parts[-1])
    last = len(lines) - 1
    while last >= 0 and not lines[last].strip():
        last -= 1
    if last >= 0 and not _parses(lines[last]):
        removed.insert(0, b"\n".join(lines[last:]))
        lines = lines[:last]
        last -= 1
        while last >= 0 and not lines[last].strip():
            last -= 1
    if last >= 0 and _parses(lines[last]) and _is_cold(lines[last]):
        removed.insert(0, b"\n".join(lines[last:]))
        lines = lines[:last]
    if not removed:
        return
    scratch.mkdir(parents=True, exist_ok=True)
    with (scratch / "torn-lines.log").open("ab") as log:
        for text in removed:
            log.write(path.name.encode() + b": " + text + b"\n")
        log.flush()
        os.fsync(log.fileno())
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as handle:
        handle.write(b"".join(line + b"\n" for line in lines))
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)


def grid_status(cells: Sequence[Cell], records: Sequence[dict[str, Any]], scratch: Path) -> list[str]:
    """
    List what keeps a grid from being complete.

    :param cells: The cells the grid should hold.
    :param records: Records read from the results file.
    :param scratch: Folder of the label files.
    :returns: One line per problem (missing, failed, timed out or capped cell, missing label file, duplicate record);
        empty when the grid is complete. A warm record skipped for cost is not a problem.
    """
    by_key: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        by_key.setdefault(str(record.get("key")), []).append(record)
    problems: list[str] = []
    for cell in cells:
        found = {timing: by_key.get(f"{cell.key}|{timing}", []) for timing in ("cold", "warm")}
        if not found["cold"] or not found["warm"]:
            problems.append(f"missing: {cell.key}")
            continue
        for timing, items in found.items():
            if len(items) > 1:
                problems.append(f"duplicate {timing} record: {cell.key}")
            record = items[-1]
            status = record.get("status")
            reason = str(record.get("skipped_reason"))
            if status == "ok" or (timing == "warm" and status == "skipped" and reason == "skipped (cost)"):
                continue
            label = {"failed": "failed", "timed_out": "timed out"}.get(str(status))
            if label is None:
                label = "capped" if status == "skipped" else f"status {status}"
            problems.append(f"{label} ({timing}): {cell.key}: {reason}")
        if _wants_labels(cell) and found["cold"][-1].get("status") == "ok" and not labels_path(scratch, cell).is_file():
            problems.append(f"missing labels: {cell.key}")
    return problems


def _window(text: str) -> tuple[day_time, day_time]:
    """Parse `HH:MM-HH:MM` (local time, start before end)."""
    try:
        start_text, end_text = text.split("-")
        start = day_time.fromisoformat(start_text)
        end = day_time.fromisoformat(end_text)
    except ValueError as exc:
        msg = f"expected HH:MM-HH:MM, got {text!r}"
        raise argparse.ArgumentTypeError(msg) from exc
    if not start < end:
        msg = f"the window start must be before its end, got {text!r}"
        raise argparse.ArgumentTypeError(msg)
    return start, end


def window_open(window: tuple[day_time, day_time], now: day_time | None = None) -> bool:
    """Return whether local time `now` (default: now) is in `[start, end)` of the window."""
    current = now if now is not None else datetime.now(UTC).astimezone().time()
    return window[0] <= current < window[1]


def _passes_and_basis(cell: Cell) -> tuple[float, str]:
    if cell.passes is not None:
        return cell.passes, f"probe x {cell.passes:g} passes"
    if cell.method in SKLEARN_METHODS:
        return float(SKLEARN_EXPECTED_ITERS), f"probe x {SKLEARN_EXPECTED_ITERS} expected iterations"
    passes = METHODS[cell.method].default_passes
    return passes, f"probe x {passes:g} passes"


class _Rates:
    """Per (method, data): the per-pass rate from the largest probed cell, used to extrapolate."""

    def __init__(self) -> None:
        self.best: dict[tuple[str, str], tuple[int, float, Cell]] = {}

    def add(self, cell: Cell, probe_s: float) -> None:
        size = cell.n * cell.k
        key = (cell.method, cell.data)
        if key not in self.best or size > self.best[key][0]:
            self.best[key] = (size, probe_s / size, cell)

    def extrapolate(self, cell: Cell) -> tuple[float, str] | None:
        found = self.best.get((cell.method, cell.data))
        if found is None:
            return None
        _, rate, source = found
        passes, _ = _passes_and_basis(cell)
        return rate * cell.n * cell.k * passes, f"extrapolated from n={source.n},k={source.k}"


def _init_requested(cell: Cell, *, is_emeans: bool) -> str | None:
    if cell.setting is not None:
        return SETTINGS[cell.setting].init
    return "given" if is_emeans else None


def _records(
    cell: Cell,
    *,
    status: str,
    reason: str | None,
    worker: dict[str, Any] | None,
    scored: dict[str, Any] | None,
    estimate_s: float | None,
    basis: str | None,
    clock: Callable[[], str],
) -> list[dict[str, Any]]:
    method = METHODS[cell.method]
    out = []
    for timing in ("cold", "warm"):
        w = worker or {}
        seconds = w.get(f"{timing}_s") if status == "ok" else None
        rec_status, rec_reason = status, reason
        if status == "ok" and timing == "warm" and seconds is None:
            rec_status, rec_reason = "skipped", w.get("warm_status", "skipped (cost)")
        info = w.get("info") or {}
        is_emeans = method.engine == "e-means"
        out.append(
            {
                "schema": SCHEMA,
                "key": f"{cell.key}|{timing}",
                "timing": timing,
                "method": cell.method,
                "engine": method.engine,
                "device": method.device,
                "backend": w.get("backend"),
                "precision": w.get("precision"),
                "env": os.environ.get("HATCH_ENV_ACTIVE"),
                "n": cell.n,
                "k": cell.k,
                "n_x_k": cell.n * cell.k,
                "d": DIM,
                "data": cell.data,
                "data_id": (w.get("data_info") or {}).get("data_id"),
                **provenance(w.get("data_info")),
                "mode": cell.mode,
                "seed": cell.seed,
                "kind": cell.kind,
                "passes_requested": cell.passes,
                "passes_used": w.get("passes_used"),
                "setting": cell.setting,
                "init_requested": _init_requested(cell, is_emeans=is_emeans),
                "init_used": info.get("init"),
                "n_train": info.get("n_train"),
                "unused_threshold": info.get("unused_threshold"),
                "train_seconds": info.get(f"train_seconds_{timing}") if status == "ok" else None,
                "assign_seconds": info.get(f"assign_seconds_{timing}") if status == "ok" else None,
                "imports_timed": cell.setting is None,
                "seconds": seconds,
                "transfer_s": w.get("warm_transfer_s" if timing == "warm" else "transfer_s"),
                "objective": (scored or {}).get("objective"),
                "objective_sum": (scored or {}).get("objective_sum"),
                "status": rec_status,
                "skipped_reason": rec_reason,
                "estimate_s": estimate_s,
                "estimate_basis": basis,
                "host": w.get("host"),
                "versions": w.get("versions"),
                "triton_cache": info.get("triton_cache"),
                "timestamp": clock(),
            }
        )
    return out


def _hours(seconds: float) -> float:
    return seconds / 3600


def run(
    cells: Iterable[Cell],
    *,
    results: Path,
    scratch: Path,
    cap_s: float | None,
    runner: Runner,
    clock: Callable[[], str] = _utc_now,
    keep_centroids: bool = False,
    may_start: Callable[[], bool] | None = None,
) -> int:
    """
    Run every cell not yet finished and append its cold and warm records.

    :param cells: Cells in execution order.
    :param results: JSONL file of records (appended to, resumed from).
    :param scratch: Directory for the probe cache and centroids.
    :param cap_s: Per-seed time cap in seconds; None disables the cap.
    :param runner: Probe, train and score implementation.
    :param clock: Timestamp source.
    :param keep_centroids: Keep saved centroids after scoring.
    :param may_start: Asked before each unfinished cell; when it says no, no further cell starts.
    :returns: 0 when the grid finished (skipped, timed-out and failed cells are records, not errors), or
        `EXIT_WINDOW_CLOSED` when `may_start` stopped it.
    """
    scratch.mkdir(parents=True, exist_ok=True)
    probes_path = scratch / "probes.jsonl"
    repair_tail(results, scratch)
    repair_tail(probes_path, scratch)
    done = {r.get("key") for r in _read_jsonl(results)}
    probes = {r["key"]: float(r["seconds"]) for r in _read_jsonl(probes_path) if "key" in r}
    rates = _Rates()
    cell_list = list(cells)
    total = len(cell_list)
    for index, cell in enumerate(cell_list, start=1):
        if f"{cell.key}|cold" in done and f"{cell.key}|warm" in done:
            sys.stderr.write(f"[{index}/{total}] already done: {cell.key}\n")
            if cell.setting is None and cell.probe_key in probes:
                rates.add(cell, probes[cell.probe_key])
            continue
        if may_start is not None and not may_start():
            sys.stderr.write(f"[{index}/{total}] window closed, stopping before {cell.key}\n")
            return EXIT_WINDOW_CLOSED
        records = _run_cell(cell, cap_s, runner, rates, probes, probes_path, clock, keep_centroids)
        _append(results, records)
        sys.stderr.write(f"[{index}/{total}] {records[0]['status']}: {cell.key}\n")
    return 0


def _run_cell(
    cell: Cell,
    cap_s: float | None,
    runner: Runner,
    rates: _Rates,
    probes: dict[str, float],
    probes_path: Path,
    clock: Callable[[], str],
    keep_centroids: bool,
) -> list[dict[str, Any]]:
    estimate_s: float | None = None
    basis: str | None = None

    def fail(status: str, reason: str) -> list[dict[str, Any]]:
        return _records(
            cell,
            status=status,
            reason=reason,
            worker=None,
            scored=None,
            estimate_s=estimate_s,
            basis=basis,
            clock=clock,
        )

    def skipped() -> list[dict[str, Any]]:
        assert estimate_s is not None  # noqa: S101
        return fail("skipped", f"not run: est. {_hours(estimate_s):.1f} h")

    try:
        if cell.setting is not None:
            # Small cells: no probe and no cap, always cold and warm.
            warm = True
        else:
            guess = rates.extrapolate(cell)
            if cap_s is not None and guess is not None and guess[0] > EXTRAPOLATION_FACTOR * cap_s:
                estimate_s, basis = guess
                return skipped()
            if cell.probe_key not in probes:
                probes[cell.probe_key] = runner.probe(cell)
                _append(probes_path, [{"key": cell.probe_key, "seconds": probes[cell.probe_key]}])
            probe_s = probes[cell.probe_key]
            rates.add(cell, probe_s)
            passes, basis = _passes_and_basis(cell)
            estimate_s = probe_s * passes
            if cap_s is not None and estimate_s > cap_s:
                return skipped()
            warm = METHODS[cell.method].device == "gpu" or estimate_s <= WARM_MAX_S
        worker = runner.train(cell, warm=warm)
        path = worker["centroids_path"]
        try:
            scored = runner.score(cell, path)
        finally:
            if not keep_centroids:
                Path(path).unlink(missing_ok=True)
        return _records(
            cell,
            status="ok",
            reason=None,
            worker=worker,
            scored=scored,
            estimate_s=estimate_s,
            basis=basis,
            clock=clock,
        )
    except subprocess.TimeoutExpired as exc:
        hours = _hours(float(exc.timeout)) if exc.timeout is not None else 0.0
        return fail("timed_out", f"timed out after {hours:.1f} h")
    except WorkerError as exc:
        return fail("failed", str(exc)[-TAIL_CHARS:])


def _size(text: str) -> tuple[int, int]:
    """Parse `NxK` into `(n, k)`."""
    try:
        n_text, k_text = text.lower().split("x")
        n, k = int(n_text), int(k_text)
    except ValueError as exc:
        msg = f"expected NxK, got {text!r}"
        raise argparse.ArgumentTypeError(msg) from exc
    if not 1 <= k <= n:
        msg = f"k must be in [1, n], got {text!r}"
        raise argparse.ArgumentTypeError(msg)
    return n, k


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="tiny CPU grid, results under scratch/smoke/")
    parser.add_argument("--results", type=Path, default=None)
    parser.add_argument("--scratch", type=Path, default=BENCH_DIR / "scratch")
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--data", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="default: 0 1 2, or 0 to 9 with --defaults")
    parser.add_argument("--cap-min", type=float, default=DEFAULT_CAP_MIN)
    parser.add_argument("--no-cap", action="store_true")
    parser.add_argument("--timeout-min", type=float, default=None)
    parser.add_argument("--keep-centroids", action="store_true")
    parser.add_argument("--kind", choices=["main", "sweep", "all"], default="all")
    parser.add_argument("--defaults", action="store_true", help="the small-size grid with four settings per cell")
    parser.add_argument("--sizes", nargs="+", type=_size, default=None, metavar="NxK", help="with --defaults")
    parser.add_argument("--settings", nargs="+", choices=list(SETTINGS), default=None, help="with --defaults")
    parser.add_argument("--window", type=_window, default=None, metavar="HH:MM-HH:MM", help="start cells only then")
    parser.add_argument("--status", action="store_true", help="run nothing; list missing and failed cells")
    return parser


def _usage_error(message: str) -> int:
    sys.stderr.write(message + "\n")
    return 2


def _print_status(cells: list[Cell], results: Path, scratch: Path) -> int:
    records = _read_jsonl(results)
    present = {str(r.get("key")) for r in records}
    methods = sorted({c.method for c in cells})
    sys.stdout.write(f"results file: {results}\n")
    for method in methods:
        mine = [c for c in cells if c.method == method]
        finished = sum(1 for c in mine if f"{c.key}|cold" in present and f"{c.key}|warm" in present)
        sys.stdout.write(f"{method}: expected {len(mine)}, finished {finished}, missing {len(mine) - finished}\n")
    sys.stdout.write(f"expected {len(cells)} cells in all\n")
    problems = grid_status(cells, records, scratch)
    broken = [
        f"{path}:{number}: malformed line"
        for path in (results, scratch / "probes.jsonl")
        for number in malformed_lines(path)
    ]
    for line in [*problems, *broken]:
        sys.stdout.write(line + "\n")
    return 1 if problems or broken else 0


def main() -> int:
    """Run the grid from the command line."""
    args = _parser().parse_args()
    if args.defaults and args.kind != "all":
        return _usage_error("--defaults cannot be combined with --kind main or sweep")
    if (args.sizes is not None or args.settings is not None) and not args.defaults:
        return _usage_error("--sizes and --settings need --defaults")
    if args.defaults and args.methods is not None:
        lloyd = [m for m in args.methods if m in METHODS and METHODS[m].engine != "e-means"]
        if lloyd:
            return _usage_error(f"--defaults runs e-means methods only, not {lloyd}")
    if args.methods is not None:
        methods = list(args.methods)
    elif args.status:
        methods = list(METHODS)  # the expected grid does not depend on what this env can run
    else:
        methods = []
        for name, spec in METHODS.items():
            reason = spec.available()
            if reason is None:
                methods.append(name)
            else:
                sys.stderr.write(f"method {name} unavailable: {reason}\n")
    datasets = list(args.data) if args.data else list(DATASETS)
    for name in datasets:
        if name not in DATASETS:
            return _usage_error(f"unknown dataset {name}")
        reason = DATASETS[name].available()
        if reason is not None and args.data and not args.status:
            return _usage_error(f"dataset {name} unavailable: {reason}")
    if not args.status:
        datasets = [d for d in datasets if DATASETS[d].available() is None]
    unknown = [m for m in methods if m not in METHODS]
    if unknown:
        return _usage_error(f"unknown methods: {unknown}")

    if args.defaults:
        if args.smoke:
            cells = defaults_grid(methods, datasets, seeds=(0,), sizes=((1_000, 32),))
        else:
            cells = defaults_grid(
                methods,
                datasets,
                seeds=args.seeds if args.seeds is not None else DEFAULTS_SEEDS,
                sizes=args.sizes if args.sizes is not None else DEFAULTS_SIZES,
                settings=args.settings if args.settings is not None else tuple(SETTINGS),
            )
        default_results = BENCH_DIR / "results" / "defaults.jsonl"
        smoke_name = "defaults.jsonl"
    else:
        seeds = args.seeds if args.seeds is not None else list(SEEDS)
        cells = smoke_grid(methods, datasets) if args.smoke else full_grid(methods, datasets, seeds)
        default_results = BENCH_DIR / "results" / "speed.jsonl"
        smoke_name = "speed.jsonl"
    if args.kind != "all":
        cells = [c for c in cells if c.kind == args.kind]
    scratch: Path = args.scratch / "smoke" if args.smoke else args.scratch
    results: Path = args.results or (scratch / smoke_name if args.smoke else default_results)
    if args.status:
        return _print_status(cells, results, scratch)
    cap_s = None if args.no_cap else args.cap_min * 60
    if args.timeout_min is not None:
        timeout_s: float | None = args.timeout_min * 60
    else:
        timeout_s = None if cap_s is None else 2 * cap_s
    window = args.window
    start = time.perf_counter()
    code = run(
        cells,
        results=results,
        scratch=scratch,
        cap_s=cap_s,
        runner=SubprocessRunner(scratch, timeout_s),
        keep_centroids=args.keep_centroids,
        may_start=None if window is None else (lambda: window_open(window)),
    )
    sys.stderr.write(f"grid finished in {time.perf_counter() - start:.1f} s, results in {results}\n")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
