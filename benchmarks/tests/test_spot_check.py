# SPDX-FileCopyrightText: 2026-present ogaude <ogaude.code@proton.me>
#
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from typing import Any

import pytest

import report
import report_notes
from report import render
from spot_check import HEADING, emeans_records, spot_check_section

CPU = "emeans-cpu"
NATIVE = "emeans-gpu-native-fp32"
TRITON = "emeans-gpu-triton-fp32"
DEFAULTS_FILES = {"--defaults": "none.jsonl", "--defaults-ari": "none.jsonl", "--precision": "none.jsonl"}


def rec(method: str, seed: int, seconds: float, objective: float, *, timing: str = "cold", **kw: Any) -> dict[str, Any]:
    new = kw.pop("new", False)
    out: dict[str, Any] = {
        "key": f"{method}|cohere|100000|1024|spherical|{seed}|main|default|{timing}",
        "timing": timing, "method": method, "engine": "lloyd" if method.endswith("lloyd") else "e-means",
        "device": "gpu" if "gpu" in method else "cpu", "backend": "b", "precision": "fp32", "n": 100_000, "k": 1024,
        "n_x_k": 102_400_000, "d": 768, "data": "cohere", "mode": "spherical", "seed": seed, "kind": "main",
        "passes_requested": None, "passes_used": 5.0, "seconds": seconds, "transfer_s": 0.0, "objective": objective,
        "status": "ok", "skipped_reason": None, "host": {"label": "t"}, "timestamp": "2026-12-12T10:00:00+00:00",
        "versions": {"faiss": "1.16.1", "emeans_core": "0.2.6"} if new else {"faiss": "1.16.0"},
    }  # fmt: skip
    out.update(kw)
    return out


def published() -> list[dict[str, Any]]:
    rows = [rec(CPU, s, 10.0, 100.0 + s) for s in range(3)]
    rows += [rec(m, 0, t, 100.0, timing="warm") for m, t in ((NATIVE, 1.0), (TRITON, 2.0))]
    return rows + [rec("faiss-lloyd", s, 50.0, 105.0) for s in range(3)]


def spot() -> list[dict[str, Any]]:
    warm = [rec(m, 0, t, 100.0, timing="warm", new=True) for m, t in ((NATIVE, 3.0), (TRITON, 2.0))]
    return [rec(CPU, 0, 9.0, 99.0, new=True), *warm]


def test_rerun_is_compared_with_the_published_record_of_the_same_seed() -> None:
    text = "\n".join(spot_check_section(published(), spot()))
    assert "| cohere | 100000 x 1024 | 1.0e8 | emeans-cpu | 100 | 99 | -1.00 % | 10 | 9 | x0.90 | - | - | - |" in text
    assert "emeans-core 0.2.6, faiss-cpu 1.16.1" in text
    assert "1 main settings (cohere, seed 0) were run again on 2026-12-12" in text


def test_summary_lines_are_computed() -> None:
    text = "\n".join(spot_check_section(published(), spot()))
    assert "lower objective in 1 of 1 rerun cells" in text
    assert "in 0 of the 1 rerun cells; in the published records of the same cells and seeds it was 1." in text
    worse = [rec(CPU, 0, 9.0, 126.0, new=True)]
    assert "Lloyd is better at cohere 100000 x 1024 (+20.00 %)" in "\n".join(spot_check_section(published(), worse))


def test_no_signed_zero() -> None:
    same = [rec(CPU, 0, 10.0, 99.9999999, new=True)]
    text = "\n".join(spot_check_section(published(), same))
    assert "+0.00 %" in text
    assert "-0.00" not in text


def test_transfer_is_part_of_the_time() -> None:
    old = [rec(TRITON, 0, 1.0, 1.0, transfer_s=1.0)]
    new = [rec(TRITON, 0, 1.0, 1.0, transfer_s=3.0, new=True)]
    assert "x2.00" in "\n".join(spot_check_section(old, new))


def test_section_is_empty_without_a_published_counterpart() -> None:
    assert spot_check_section([], spot()) == []


def test_emeans_records_leaves_the_lloyd_baselines_out() -> None:
    assert {r["method"] for r in emeans_records([*published(), *spot()])} == {CPU, NATIVE, TRITON}


def test_render_keeps_the_published_figures_in_the_main_table() -> None:
    text = render(published(), spot=spot())
    main = text.split("## Main results")[1].split("\n## ")[0]
    assert "101 (n=3)" in main
    assert "99 (n=" not in main
    assert text.index("## GPU engines") < text.index(HEADING) < text.index("## Pass sweep")
    versions = "  - faiss: 1.16.1\n  - emeans-core: 0.2.6"
    assert f"- versions of the spot check and of the defaults section:\n{versions}" in text
    assert report_notes.PUBLISHED_VERSIONS_NOTE in text
    assert report_notes.SPOT_CHECK_CUTS[0][0] in text
    plain = render(published())
    assert HEADING not in plain
    assert report_notes.PUBLISHED_VERSIONS_NOTE not in plain


def _write(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_main_takes_lloyd_from_results_and_emeans_from_published(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    archive = _write(tmp_path / "archive.jsonl", [r for r in published() if r["engine"] == "e-means"])
    lloyd = [r for r in published() if r["engine"] == "lloyd"]
    results = _write(tmp_path / "speed.jsonl", [*lloyd, *spot()])
    out = tmp_path / "RESULTS.md"
    argv = ["report", "--results", str(results), "--out", str(out)]
    for flag, name in DEFAULTS_FILES.items():
        argv += [flag, str(tmp_path / name)]
    monkeypatch.setattr("sys.argv", [*argv, "--published", str(archive)])
    assert report.main() == 0
    text = out.read_text()
    assert HEADING in text
    assert "50 [50-50]" in text
    monkeypatch.setattr("sys.argv", argv)
    assert report.main() == 0
    assert HEADING not in out.read_text()
    monkeypatch.setattr("sys.argv", [*argv, "--published", str(tmp_path / "gone.jsonl")])
    assert report.main() == 2
    assert "no published records at" in capsys.readouterr().err
