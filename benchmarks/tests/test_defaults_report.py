# SPDX-FileCopyrightText: 2026-present ogaude <ogaude.code@proton.me>
#
# SPDX-License-Identifier: Apache-2.0

import json
import os
import re
from pathlib import Path
from typing import Any

import pytest

import defaults_report
import report_notes
from defaults_report import (
    aggregate_defaults,
    check_ari,
    check_defaults,
    defaults_cuts,
    defaults_section,
    load_ari,
    threshold_rows,
)
from report import render
from report_util import ari_records, source_digest
from run_grid import Cell, defaults_grid

CPU = "emeans-cpu"
GPU = "emeans-gpu-triton-bf16"
SETTINGS = ("haystack", "p20-sample", "p5-kpp", "core")


def rec(
    method: str,
    setting: str | None,
    seed: int,
    objective: float,
    seconds: float,
    *,
    timing: str = "cold",
    kind: str = "defaults",
    n: int = 1000,
    k: int = 32,
    data: str = "cohere",
    **kw: Any,
) -> dict[str, Any]:
    cell = Cell(method, data, n, k, seed, kind, None, setting)
    out: dict[str, Any] = {
        "key": f"{cell.key}|{timing}", "timing": timing, "method": method, "engine": "e-means",
        "device": "gpu" if method == GPU else "cpu", "n": n, "k": k, "n_x_k": n * k, "data": data, "seed": seed,
        "kind": kind, "setting": setting, "passes_used": 5.0, "init_used": "sample", "seconds": seconds,
        "transfer_s": 0.0, "objective": objective, "train_seconds": seconds / 2, "assign_seconds": 0.01,
        "status": "ok",
    }  # fmt: skip
    out.update(kw)
    return out


def ari_line(comparison: str, a: tuple[str, str | None], b: tuple[str, str | None], value: float, **kw: Any) -> dict:
    out = {
        "comparison": comparison, "data": "cohere", "n": 1000, "k": 32, "method_a": a[0], "setting_a": a[1],
        "method_b": b[0], "setting_b": b[1], "seeds": [0], "ari": [value], "ari_median": value, "ari_min": value,
        "ari_max": value,
    }  # fmt: skip
    out.update(kw)
    return out


def four_settings(method: str = CPU, **kw: Any) -> list[dict[str, Any]]:
    objectives = {"haystack": 10.0, "p20-sample": 9.0, "p5-kpp": 9.5, "core": 8.0}
    return [rec(method, s, 0, objectives[s], 1.0 + i, **kw) for i, s in enumerate(SETTINGS)]


def test_four_settings_give_four_rows() -> None:
    records = four_settings() + four_settings(timing="warm") + four_settings(GPU)
    rows = aggregate_defaults(records)
    assert len(rows) == 12
    assert {(r.method, r.setting, r.timing) for r in rows} == {
        (m, s, t) for m in (CPU, GPU) for s in SETTINGS for t in ("cold", "warm") if (m, t) != (GPU, "warm")
    }
    assert all(r.n_seeds == 1 for r in rows)


def test_aggregate_ignores_lloyd_and_failed_records() -> None:
    bad = rec(CPU, "core", 1, 5.0, 1.0, status="failed")
    lloyd = rec("faiss-lloyd", None, 0, 5.0, 1.0, engine="lloyd", kind="main")
    assert aggregate_defaults([bad, lloyd]) == []


def _report_cell(change_for_seed: dict[int, float]) -> list[dict[str, Any]]:
    out = []
    for seed in range(10):
        out.append(rec(CPU, "haystack", seed, 100.0, 1.0))
        out.append(rec(CPU, "core", seed, 100.0 + change_for_seed.get(seed, -1.0), 2.0))
    return out


def test_worse_seeds_and_median_change() -> None:
    worse = {0: 2.0, 1: 3.0, 2: 1.0}  # three seeds above haystack, seven 1 % better
    text = "\n".join(defaults_section(_report_cell(worse), [], []))
    row = next(line for line in text.splitlines() if "| core |" in line and "`emeans-cpu`" in line)
    cells = [c.strip() for c in row.strip("|").split("|")]
    assert cells[7] == "3/10"
    assert cells[6] == "-1.00 [-1.00 to +3.00]"


def test_gpu_time_is_end_to_end() -> None:
    (gpu,) = aggregate_defaults([rec(GPU, "haystack", 0, 1.0, 2.0, transfer_s=0.5)])
    assert gpu.end_to_end == 2.5


def test_threshold_factor_uses_end_to_end() -> None:
    records = [rec(GPU, "haystack", 0, 1.0, 2.0, transfer_s=0.5), rec(CPU, "haystack", 0, 1.0, 9.0)]
    rows = aggregate_defaults(records)
    (row,) = threshold_rows(rows, defaults_report._index(rows))
    assert row.cold_factor == pytest.approx(9.0 / 2.5)
    assert row.warm_factor is None


def test_missing_values_show_a_dash_never_zero() -> None:
    text = "\n".join(defaults_section(four_settings(), [], []))
    line = next(line for line in text.splitlines() if "| p20-sample |" in line)
    cells = [c.strip() for c in line.strip("|").split("|")]
    assert cells[9] == "-"  # no warm record
    assert cells[11] == "-" and cells[12] == "-"  # no ARI records
    assert " 0 " not in line


def test_cpu_only_records_render_without_gpu_columns() -> None:
    text = "\n".join(defaults_section(four_settings() + four_settings(timing="warm"), [], []))
    assert defaults_report.HEADING in text
    assert "### Where the GPU starts to pay" not in text  # no GPU records: no threshold table
    assert "ARI between seeds" in text


def test_existing_sizes_and_ari_columns() -> None:
    speed = [
        rec(CPU, None, 0, 7.0, 3.0, kind="main", n=100_000, k=1024),
        rec(GPU, None, 0, 7.1, 1.0, kind="main", n=100_000, k=1024, transfer_s=0.2),
        rec(CPU, None, 0, 7.0, 3.0, kind="main", n=1_000_000, k=65536),
        rec(GPU, None, 0, 7.0, 1.0, kind="main", n=1_000_000, k=65536),
    ]
    ari = [
        ari_line("default-sets", (CPU, None), (GPU, None), 0.9, n=100_000, k=1024),
        ari_line("seeds", (GPU, None), (GPU, None), 0.8, n=100_000, k=1024),
    ]
    text = "\n".join(defaults_section([], speed, ari))
    assert "both (same fit)" in text
    assert "(default GPU path)" in text
    line = next(line for line in text.splitlines() if "100000 x 1024" in line and GPU in line)
    assert "0.900 [0.900-0.900]" in line and "0.800 [0.800-0.800]" in line
    assert "1.2" in line  # end to end: 1.0 + 0.2


def test_threshold_states_where_gpu_wins_and_the_gap() -> None:
    records = []
    for n, k, cpu, gpu in ((1000, 32, 1.0, 5.0), (10_000, 1_000, 5.0, 4.0), (100_000, 100, 9.0, 1.0)):
        for s in ("haystack", "p20-sample", "core"):
            for timing in ("cold", "warm"):
                # The 5-pass CPU fit always wins; the sentences are about the shipped setting only.
                cpu_s = 0.5 if s == "haystack" else cpu
                records.append(rec(CPU, s, 0, 1.0, cpu_s, n=n, k=k, timing=timing))
                records.append(rec(GPU, s, 0, 1.0, gpu, n=n, k=k, timing=timing))
    records.append(rec(CPU, None, 0, 1.0, 50.0, kind="main", n=100_000, k=1024))
    records.append(rec(GPU, None, 0, 1.0, 5.0, kind="main", n=100_000, k=1024))
    text = "\n".join(defaults_section(records, [], []))
    assert "With the defaults of emeans-haystack 0.2.0" in text
    assert "faster than the CPU at every measured n x k from 1.0e7" in text
    assert "not at 3.2e4" in text
    assert "Nothing was measured between n x k = 1.0e7 and 1.0e8" in text
    assert "RX 9060 XT is the only GPU measured" in text


def test_effects_table_has_percent_and_factor() -> None:
    records = four_settings() + four_settings(timing="warm")
    text = "\n".join(defaults_section(records, [], []))
    effects = text.split("### The three effects")[1].split("###")[0]
    line = next(line for line in effects.splitlines() if "`emeans-cpu`" in line)
    assert "-10.00" in line and "-5.00" in line and "-20.00" in line  # passes only, seeding only, both
    assert "x2.00" in line and "x3.00" in line and "x4.00" in line  # warm seconds 2, 3, 4 against 1


def test_decision_text_is_rendered_when_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(report_notes, "DEFAULTS_DECISION", "")
    assert "OWNER DECISION" not in "\n".join(defaults_section(four_settings(), [], []))
    monkeypatch.setattr(report_notes, "DEFAULTS_DECISION", "OWNER DECISION")
    text = defaults_section(four_settings(), [], [])
    assert text[0] == defaults_report.HEADING
    assert text[2] == "OWNER DECISION"
    assert text.count(defaults_report.HEADING) == 1


def test_check_defaults_lists_missing_and_few_seeds() -> None:
    cells = defaults_grid([CPU], ["random"], seeds=range(10), sizes=((1000, 32),))
    records = []
    for cell in cells:
        for timing in ("cold", "warm"):
            records.append(rec(CPU, cell.setting, cell.seed, 1.0, 1.0, timing=timing, data="random"))
    full = list(records)
    problems = check_defaults(full, [CPU], ["random"])
    assert not any("fewer than" in p for p in problems)
    assert all(p.startswith("missing") for p in problems)  # the other three sizes
    # drop seed 9 of one setting, cold and warm: one missing pair and a seed-count problem
    pruned = [r for r in full if not (r["seed"] == 9 and r["setting"] == "core")]
    problems = check_defaults(pruned, [CPU], ["random"])
    assert any(p.startswith("missing cold defaults record") and "|9|defaults|default|core" in p for p in problems)
    assert any(p.startswith("missing warm defaults record") and "|9|defaults|default|core" in p for p in problems)
    assert any("fewer than 10 seeds (9)" in p and "'core'" in p for p in problems)


def test_check_defaults_reports_a_cell_whose_seeds_all_failed() -> None:
    records = []
    for cell in defaults_grid([CPU], ["random"], seeds=range(10), sizes=((1000, 32),)):
        for timing in ("cold", "warm"):
            record = rec(CPU, cell.setting, cell.seed, 1.0, 1.0, timing=timing, data="random")
            records.append(dict(record, status="failed") if cell.setting == "core" else record)
    few = [p for p in check_defaults(records, [CPU], ["random"]) if "fewer than" in p]
    assert len(few) == 1
    assert "fewer than 10 seeds (0)" in few[0] and "'core'" in few[0]


def test_check_defaults_reports_everything_when_empty() -> None:
    problems = check_defaults([], [CPU], ["random"])
    assert len(problems) == 2 * 10 * 4 * 4  # cold and warm, 10 seeds, 4 settings, 4 sizes
    assert all(p.startswith("missing") for p in problems)


def _sources(defaults: list[dict], speed: list[dict]) -> dict:
    return dict(source_digest(ari_records(defaults, speed)))


def test_check_ari_absent_and_without_sources() -> None:
    (absent,) = check_ari([], [], [])
    assert absent.startswith("missing")
    (nosrc,) = check_ari([ari_line("seeds", (CPU, None), (CPU, None), 0.5)], [], [])
    assert nosrc.startswith("missing") and "sources" in nosrc


def test_check_ari_stale_and_current() -> None:
    defaults = four_settings()
    line = ari_line("seeds", (CPU, "core"), (CPU, "core"), 0.5, sources=_sources(defaults, []))
    assert check_ari([line], list(reversed(defaults)), []) == []  # same records, any order
    stale = check_ari([line], [*defaults, rec(CPU, "core", 1, 1.0, 1.0)], [])
    (problem,) = stale
    assert problem.startswith("stale") and "4 records" in problem and "5" in problem
    changed = [dict(r, objective=r["objective"] + 1) for r in defaults]
    (problem,) = check_ari([line], changed, [])
    assert problem.startswith("stale")


def test_check_ari_ignores_file_dates(tmp_path: Path) -> None:
    defaults = four_settings()
    line = ari_line("seeds", (CPU, "core"), (CPU, "core"), 0.5, sources=_sources(defaults, []))
    path = tmp_path / "ari.jsonl"
    path.write_text(json.dumps(line) + "\n", encoding="utf-8")
    os.utime(path, (1, 1))  # an old file date changes nothing
    assert check_ari(load_ari(path), defaults, []) == []
    assert load_ari(tmp_path / "absent.jsonl") == []


def test_cuts_are_computed_from_records() -> None:
    assert defaults_cuts([]) == ()
    cuts = defaults_cuts(four_settings() + four_settings(GPU))
    assert len(cuts) == 5
    assert "1000 x 32" in cuts[1][0]


def test_render_with_defaults_has_section_before_the_pass_sweep() -> None:
    main = [rec(CPU, None, 0, 7.0, 3.0, kind="main", n=100_000, k=1024, mode="euclidean", backend="b",
                precision="fp32", passes_requested=None, device="cpu", host={"label": "t"}, versions={})]  # fmt: skip
    text = render(main, defaults=four_settings(), defaults_ari=[])
    assert text.index(defaults_report.HEADING) < text.index("## Pass sweep")
    assert text.index("## Main results") < text.index(defaults_report.HEADING)
    assert "No Lloyd baselines at the small sizes" in text
    plain = render(main)
    assert defaults_report.HEADING not in plain


def test_defaults_report_does_not_import_report() -> None:
    source = Path(defaults_report.__file__).read_text(encoding="utf-8")
    assert not re.search(r"^(import report$|from report import)", source, flags=re.MULTILINE)
