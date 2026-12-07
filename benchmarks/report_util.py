# SPDX-FileCopyrightText: 2026-present ogaude <ogaude.code@proton.me>
#
# SPDX-License-Identifier: Apache-2.0

"""Report helpers shared by the report scripts: record loading, number and table formatting, record digest."""

import hashlib
import json
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

ABOVE_1E10 = 1e10
_BIG = 1000


def load_records(path: Path) -> list[dict[str, Any]]:
    """
    Read records, ignoring malformed lines and keeping the last record of a repeated key.

    :param path: JSONL file.
    :returns: The records in file order.
    """
    by_key: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            sys.stderr.write(f"{path}:{number}: malformed line ignored\n")
            continue
        key = record.get("key")
        if key is None:
            continue
        if key not in by_key:
            order.append(key)
        by_key[key] = record
    return [by_key[key] for key in order]


def _num(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.3g}" if abs(value) < _BIG else f"{value:.0f}"


def _span(median: float, low: float, high: float) -> str:
    return f"{_num(median)} [{_num(low)}-{_num(high)}]"


def _nxk(n: int, k: int) -> str:
    value = n * k
    text = f"{value:.1e}".replace("e+0", "e").replace("e+", "e")
    return f"{text} (>= 1e10)" if value >= ABOVE_1E10 else text


def _table(header: list[str], body: list[list[str]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(row) + " |" for row in body]
    out.append("")
    return out


def ari_records(defaults: Iterable[dict[str, Any]], speed: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Select the records the ARI between settings, devices and default sets is computed from.

    :param defaults: Records of the defaults grid.
    :param speed: Records of the main speed grid.
    :returns: The cold e-means records with status ok: all of `defaults`, the `main` kind of `speed`. Lloyd, sweep,
        warm and not-ok records are left out, so they cannot change what the ARI file says it was computed from.
    """

    def wanted(record: dict[str, Any]) -> bool:
        return record.get("engine") == "e-means" and record.get("timing") == "cold" and record.get("status") == "ok"

    return [r for r in defaults if wanted(r)] + [r for r in speed if wanted(r) and r.get("kind") == "main"]


def source_digest(records: Iterable[dict[str, Any]]) -> dict[str, int | str]:
    """
    Fingerprint a set of records by their content, not by file bytes or dates.

    :param records: Parsed records.
    :returns: The record count and the SHA-256 of the sorted canonical JSON lines (sorted keys), so it is the same
        for any order of the records and for a copy of the file, and changes when a record is added, removed or changed.
    """
    lines = sorted(json.dumps(r, sort_keys=True) for r in records)
    digest = hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
    return {"records": len(lines), "sha256": digest}
