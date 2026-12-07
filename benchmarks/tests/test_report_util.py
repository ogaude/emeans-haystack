# SPDX-FileCopyrightText: 2026-present ogaude <ogaude.code@proton.me>
#
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path
from typing import Any

import report
import report_util
from report_util import ari_records, source_digest


def rec(key: str, **kw: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "key": key, "engine": "e-means", "timing": "cold", "status": "ok", "kind": "main", "seconds": 1.0,
    }  # fmt: skip
    out.update(kw)
    return out


def test_digest_ignores_order() -> None:
    a, b, c = rec("a"), rec("b"), rec("c")
    assert source_digest([a, b, c]) == source_digest([c, a, b])
    assert source_digest([a, b, c])["records"] == 3


def test_digest_ignores_file_dates(tmp_path: Path) -> None:
    lines = [json.dumps(rec(k)) for k in "abc"]
    first, second = tmp_path / "first.jsonl", tmp_path / "second.jsonl"
    first.write_text("\n".join(lines) + "\n")
    second.write_text("\n".join(reversed(lines)) + "\n")
    os.utime(second, (1_000_000_000, 1_000_000_000))
    assert source_digest(report_util.load_records(first)) == source_digest(report_util.load_records(second))


def test_digest_changes_with_the_records() -> None:
    base = [rec("a"), rec("b")]
    digest = source_digest(base)
    assert source_digest([*base, rec("c")]) != digest
    assert source_digest(base[:1]) != digest
    assert source_digest([rec("a", seconds=2.0), rec("b")]) != digest
    assert source_digest([rec("a", extra=1), rec("b")]) != digest


def test_ari_records_leave_out_lloyd_sweep_warm_and_failed() -> None:
    kept_defaults = rec("d1", kind="defaults")
    kept_main = rec("m1")
    speed = [
        kept_main,
        rec("lloyd", engine="lloyd"),
        rec("sweep", kind="sweep"),
        rec("warm", timing="warm"),
        rec("failed", status="failed"),
        rec("skipped", status="skipped"),
    ]
    defaults = [kept_defaults, rec("dw", kind="defaults", timing="warm"), rec("dl", kind="defaults", engine="lloyd")]
    assert ari_records(defaults, speed) == [kept_defaults, kept_main]


def test_new_lloyd_record_does_not_change_the_digest() -> None:
    speed = [rec("m1"), rec("m2")]
    before = source_digest(ari_records([], speed))
    after = source_digest(ari_records([], [*speed, rec("lloyd", engine="lloyd")]))
    assert before == after


def test_load_records_is_still_importable_from_report() -> None:
    assert report.load_records is report_util.load_records
