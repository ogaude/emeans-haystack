# SPDX-FileCopyrightText: 2026-present ogaude <ogaude.code@proton.me>
#
# SPDX-License-Identifier: Apache-2.0

"""The spot check of RESULTS.md: a few main cells rerun on newer engine versions, against the published records."""

import statistics
from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Any

import report_notes as notes
from report_util import _num, _nxk, _table

HEADING = "## Spot check on current versions"
CPU = "emeans-cpu"
NATIVE_FP32 = "emeans-gpu-native-fp32"
TRITON_FP32 = "emeans-gpu-triton-fp32"
LLOYD = ("faiss-lloyd", "sklearn-lloyd")

Cell = tuple[str, str, int, int]  # method, data, n, k


def emeans_records(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Select the e-means records of a speed file that also holds the Lloyd baselines.

    :param records: Speed records.
    :returns: The records of the e-means methods, in file order.
    """
    return [r for r in records if r.get("method") not in LLOYD]


def _seconds(record: dict[str, Any]) -> float:
    """End-to-end time: the fit plus the host-to-device copy."""
    return float(record["seconds"]) + float(record.get("transfer_s") or 0.0)


def _pairs(
    published: Iterable[dict[str, Any]], spot: Iterable[dict[str, Any]]
) -> dict[Cell, dict[str, list[tuple[dict[str, Any], dict[str, Any]]]]]:
    old = {r["key"]: r for r in published if r.get("status") == "ok"}
    out: dict[Cell, dict[str, list[tuple[dict[str, Any], dict[str, Any]]]]] = defaultdict(lambda: defaultdict(list))
    for r in spot:
        if r.get("status") == "ok" and r.get("key") in old:
            out[(r["method"], r["data"], r["n"], r["k"])][r["timing"]].append((old[r["key"]], r))
    return out


def _change(old: dict[str, Any], new: dict[str, Any]) -> float:
    return round((new["objective"] / old["objective"] - 1) * 100, 2) + 0.0  # + 0.0 turns -0.0 into 0.0


def _ratio(pairs: Sequence[tuple[dict[str, Any], dict[str, Any]]]) -> float | None:
    return statistics.median(_seconds(b) / _seconds(a) for a, b in pairs) if pairs else None


def _times(value: float | None) -> str:
    return "-" if value is None else f"x{value:.2f}"


def _spread(values: Sequence[float], form: str) -> str:
    return f"{statistics.median(values):{form}} ({min(values):{form}} to {max(values):{form}})"


def _versions(records: Iterable[dict[str, Any]], key: str) -> str:
    found = sorted({str(v) for r in records if (v := (r.get("versions") or {}).get(key))})
    return ", ".join(found) or "not recorded"


def _lloyd_line(published: Sequence[dict[str, Any]], spot: Sequence[dict[str, Any]]) -> str | None:
    """Compare the CPU spot check with the best Lloyd median of each cell, as the main comparison does."""
    lloyd: dict[tuple[str, int, int], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in published:
        if r.get("status") == "ok" and r["method"] in LLOYD and r["kind"] == "main" and r["timing"] == "cold":
            lloyd[(r["data"], r["n"], r["k"])][r["method"]].append(r["objective"])
    lower, higher = 0, []
    for r in spot:
        cell = (r["data"], r["n"], r["k"])
        if r["method"] != CPU or r.get("status") != "ok" or r["timing"] != "cold" or cell not in lloyd:
            continue
        gap = r["objective"] / min(statistics.median(v) for v in lloyd[cell].values()) - 1
        if gap <= 0:
            lower += 1
        else:
            higher.append(f"{r['data']} {r['n']} x {r['k']} ({gap * 100:+.2f} %)")
    total = lower + len(higher)
    if not total:
        return None
    return (
        f"- Against Lloyd's k-means (published baselines, not rerun), CPU e-means at 5 passes has the lower objective "
        f"in {lower} of {total} rerun cells that have a Lloyd run"
        + (f"; Lloyd is better at {', '.join(higher)}." if higher else ".")
    )


def _native_line(spot: Sequence[dict[str, Any]], published: Sequence[dict[str, Any]]) -> str | None:
    """Say in how many rerun cells native FP32 is the faster FP32 engine (warm, end to end), now and as published."""

    def wins(records: Iterable[dict[str, Any]], keys: set[str]) -> tuple[list[str], int]:
        by: dict[tuple[str, int, int], dict[str, float]] = defaultdict(dict)
        for r in records:
            if r.get("status") == "ok" and r["timing"] == "warm" and r["key"] in keys:
                by[(r["data"], r["n"], r["k"])][r["method"]] = _seconds(r)
        both = {c: v for c, v in sorted(by.items()) if NATIVE_FP32 in v and TRITON_FP32 in v}
        return [f"{n} x {k}" for (_d, n, k), v in both.items() if v[NATIVE_FP32] < v[TRITON_FP32]], len(both)

    keys = {r["key"] for r in spot}
    now, total = wins(spot, keys)
    before, _ = wins(published, keys)
    if not total:
        return None
    return (
        f"- Native FP32 is faster than Triton FP32 (warm, end to end) in {len(now)} of the {total} rerun cells"
        + (f" ({', '.join(now)})" if now else "")
        + f"; in the published records of the same cells and seeds it was {len(before)}."
    )


def spot_check_section(published: Sequence[dict[str, Any]], spot: Sequence[dict[str, Any]]) -> list[str]:
    """
    Render the comparison of the rerun cells with the published records of the same method, cell and seed.

    :param published: Records the main tables of the page are made from.
    :param spot: E-means records of the rerun on newer versions.
    :returns: Markdown lines; empty when no rerun record has a published counterpart.
    """
    cells = _pairs(published, spot)
    if not cells:
        return []
    settings = sorted({c[1:] for c in cells}, key=lambda c: (c[0], c[1], c[2]))
    seeds = sorted({r["seed"] for r in spot})
    data = ", ".join(sorted({c[0] for c in settings}))
    dates = sorted({str(r["timestamp"])[:10] for r in spot if r.get("timestamp")})
    ran = f" on {dates[0]}" if len(dates) == 1 else f" on {dates[0]} and {dates[-1]}" if dates else ""
    rocm = [r for r in spot if "triton" in r["method"]]
    out = [
        HEADING,
        "",
        (
            "The published records above (and the pass sweep) were made with older versions, named per method in the "
            f"header. {len(settings)} main settings ({data}, seed "
            f"{', '.join(map(str, seeds))}) were run again{ran} with "
            f"emeans-core {_versions(spot, 'emeans_core')}, faiss-cpu {_versions(spot, 'faiss')}"
            + (f" and {_versions(rocm, 'emeans_source')}" if rocm else "")
            + ", from the same starting centroids. The table compares each rerun with the published record of the same "
            "method, cell and seed; it has one seed per cell, so it shows no spread. Times are end to end (the "
            "host-to-device copy included), as factors of the published time."
        ),
        "",
    ]
    body = []
    by_method: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for method, name, n, k in sorted(cells, key=lambda c: (c[1], c[2], c[3], c[0])):
        pairs = cells[(method, name, n, k)]
        cold, warm = pairs.get("cold", []), pairs.get("warm", [])
        ref = cold or warm
        change = statistics.median(_change(a, b) for a, b in ref)
        by_method[method]["objective"].append(change)
        cold_ratio, warm_ratio = _ratio(cold), _ratio(warm)
        if cold_ratio is not None:
            by_method[method]["cold"].append(cold_ratio)
        if warm_ratio is not None:
            by_method[method]["warm"].append(warm_ratio)

        def median(side: int, rows: Sequence[tuple[dict[str, Any], dict[str, Any]]], what: str) -> float | None:
            values = [p[side]["objective"] if what == "objective" else _seconds(p[side]) for p in rows]
            return statistics.median(values) if values else None

        body.append(
            [
                name, f"{n} x {k}", _nxk(n, k), method,
                f"{median(0, ref, 'objective'):.5g}", f"{median(1, ref, 'objective'):.5g}", f"{change:+.2f} %",
                _num(median(0, cold, "s")), _num(median(1, cold, "s")), _times(cold_ratio),
                _num(median(0, warm, "s")), _num(median(1, warm, "s")), _times(warm_ratio),
            ]
        )  # fmt: skip
    out += _table(
        ["data", "n x k", "n x k value", "method", "objective published", "objective rerun", "change",
         "cold s published", "cold s rerun", "cold factor", "warm s published", "warm s rerun", "warm factor"],
        body,
    )  # fmt: skip
    for method, values in sorted(by_method.items()):
        line = f"- `{method}`: objective change, median {_spread(values['objective'], '+.2f')} %"
        for timing in ("cold", "warm"):
            if values[timing]:
                line += f"; {timing} time, median factor {_spread(values[timing], '.2f')}"
        out.append(line + ".")
    out += [line for line in (_lloyd_line(published, spot), _native_line(spot, published)) if line]
    out += [
        "",
        notes.SPOT_CHECK_NOTE,
        "",
        notes.WARM_COPY_NOTE,
        "",
        notes.NATIVE_SLOWDOWN_NOTE,
        "",
        notes.REVIVAL_NOTE,
        "",
    ]
    return out
