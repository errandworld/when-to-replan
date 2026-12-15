"""Diagnostic measures per strategy: how the agent behaved, what it spent, and how it failed.

    python -m metrics.diagnostics results/gemini-flash-lite --set pilot
    python -m metrics.diagnostics results/* --set pilot --per-cell

Three tables over the episodes that finished: behaviour, budget and time, and the five failure
categories in the order the rules apply in, recomputed from the traces as `metrics.analysis` does. `metrics.summarize` answers the research question;
this describes the behaviour behind the answer.

Two definitions, since both can be read more than one way. Cap hits are the token and action
caps only: the step limit binds even under `--uncapped`, so it gets a column of its own, and an
uncapped run says so instead of printing a rate of zero. Excess writes is write calls minus the
oracle's, taken from the trace, so the traces must sit next to the records; it is averaged over
successes only, since a failed episode stops early and would score as efficient.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path, PureWindowsPath
from typing import Any

from metrics.failure import categorize
from metrics.summarize import STRATEGIES, load_records, mixed_runs_warning

ROOT = Path(__file__).resolve().parents[1]
BUDGET_CAPS = ("token_cap", "action_cap")
CATEGORIES = ("stale_plan_execution", "goal_drift", "step_cap", "budget_exhaustion", "other")


def with_current_categories(records: list[dict[str, Any]], root: Path = ROOT) -> list[dict[str, Any]]:
    """The records with `failure_category` recomputed from each failed episode's trace under the
    current rules. The label stored in a results file is the one the rules gave when the episode
    ran, and those rules have changed since, so it is never counted. A failed episode whose trace
    is missing gets None and shows up as uncategorised."""
    out = []
    for r in records:
        if r.get("success") or r.get("infrastructure_failure"):
            out.append(r)
            continue
        trace = load_trace(r, root)
        out.append({**r, "failure_category": categorize(trace) if trace else None})
    return out


def load_trace(record: dict[str, Any], root: Path = ROOT) -> "dict[str, Any] | None":
    """The episode's whole trace, or None when it is not there. `trace_path` is absolute on the
    machine that ran the episode, so pulled results are found again from `results/` on."""
    raw = record.get("trace_path")
    if not raw:
        return None
    path = Path(raw)
    if not path.is_file():
        # PureWindowsPath splits on both separators, so a path recorded on Windows is found too.
        parts = PureWindowsPath(raw).parts
        if "results" in parts:
            path = root.joinpath(*parts[parts.index("results"):])
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def trace_summary(record: dict[str, Any], root: Path = ROOT) -> "dict[str, Any] | None":
    """The episode's trace summary, or None when the trace is not there."""
    trace = load_trace(record, root)
    return trace.get("summary") if trace else None


def oracle_actions(summary: dict[str, Any]) -> "int | None":
    """The replanning reference, or the undisrupted optimum when the scenario carries no
    reference: the fallback `errandworld.episode` uses."""
    return summary.get("reference_actions") or summary.get("optimal_actions")


def _finished(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in records if not r.get("infrastructure_failure")]


def _col(records: list[dict[str, Any]], key: str) -> list:
    return [r[key] for r in records if r.get(key) is not None]


def _mean(values: list) -> "float | None":
    return sum(values) / len(values) if values else None


def _ratio(numerator: float, denominator: float) -> "float | None":
    return numerator / denominator if denominator else None


def _total(records: list[dict[str, Any]], key: str) -> float:
    return sum(_col(records, key))


def behaviour_row(group: str, records: list[dict[str, Any]], root: Path = ROOT) -> dict[str, Any]:
    ok = _finished(records)
    excess = []
    for r in ok:
        if not r.get("success"):
            continue
        summary = trace_summary(r, root)
        oracle = oracle_actions(summary) if summary else None
        if oracle and r.get("write_calls") is not None:
            excess.append(r["write_calls"] - oracle)
    return {
        "group": group,
        "n": len(ok),
        "invalid": _ratio(_total(ok, "invalid_write_calls"), _total(ok, "write_calls")),
        "writes": _mean(_col(ok, "write_calls")),
        "reads": _mean(_col(ok, "read_calls")),
        "excess": _mean(excess),
        "excess_n": len(excess),
        "revisions": _mean(_col(ok, "revisions")),
        "progress": _mean(_col(ok, "progress_rate")),
        "recovery": _ratio(_total(ok, "recovered_disruptions"), _total(ok, "recoverable_disruptions")),
        "fired": _total(ok, "disruptions_fired"),
        "scheduled": _total(ok, "disruptions_scheduled"),
    }


def budget_row(group: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    ok = _finished(records)
    tokens = [
        r["input_tokens"] + r["cached_input_tokens"] + r["output_tokens"]
        for r in ok if r.get("input_tokens") is not None
    ]
    return {
        "group": group,
        "n": len(ok),
        "cap_hits": sum(r.get("stop_reason") in BUDGET_CAPS for r in ok),
        "step_cap": sum(r.get("stop_reason") == "step_cap" for r in ok),
        "llm_calls": _mean(_col(ok, "llm_calls")),
        "tokens": _mean(tokens),
        "llm_s": _mean(_col(ok, "llm_seconds")),
        "tool_s": _mean(_col(ok, "tool_seconds")),
        "wall_s": _mean(_col(ok, "wall_clock_s")),
    }


def failure_row(group: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    ok = _finished(records)
    row: dict[str, Any] = {"group": group, "n": len(ok), "success": sum(bool(r["success"]) for r in ok)}
    counted = 0
    for category in CATEGORIES:
        row[category] = sum(r.get("failure_category") == category for r in ok)
        counted += row[category]
    # Otherwise an uncategorised failure vanishes between the two totals.
    row["uncategorised"] = len(ok) - row["success"] - counted
    # A 300-call episode has many more chances to match the stale-plan rule, so this count leaves
    # the step-limit episodes out.
    row["stale_no_step_cap"] = sum(r.get("failure_category") == "stale_plan_execution"
                                   and r.get("stop_reason") != "step_cap" for r in ok)
    return row


def all_uncapped(records: list[dict[str, Any]]) -> bool:
    """True when every episode ran with the caps cleared, so a cap-hit rate means nothing."""
    caps = [r.get("caps") for r in records if isinstance(r.get("caps"), dict)]
    return bool(caps) and all(c.get("uncapped") for c in caps)


def groups(records: list[dict[str, Any]], per_cell: bool) -> "list[tuple[str, list[dict[str, Any]]]]":
    """(label, records) per strategy, or per cell and strategy with --per-cell."""
    buckets: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        key = (r["length_level"], r["disruption_level"], r["strategy"]) if per_cell else (r["strategy"],)
        buckets[key].append(r)
    order = {s: i for i, s in enumerate(STRATEGIES)}
    out = []
    for key in sorted(buckets, key=lambda k: (k[:-1], order.get(k[-1], len(STRATEGIES)))):
        label = f"L{key[0]}_D{key[1]} {key[2]}" if per_cell else key[0]
        out.append((label, buckets[key]))
    return out


def _cell(value: Any, spec: str) -> str:
    return "-" if value is None else format(value, spec)


def _table(title: str, columns: "list[tuple[str, str, str]]", rows: list[dict[str, Any]]) -> None:
    print(f"\n{title}")
    lines = [[head for head, _, _ in columns]]
    lines += [[_cell(row[key], spec) for _, key, spec in columns] for row in rows]
    widths = [max(len(line[i]) for line in lines) for i in range(len(columns))]
    for i, line in enumerate(lines):
        print("  ".join(
            text.ljust(width) if j == 0 else text.rjust(width)
            for j, (text, width) in enumerate(zip(line, widths))
        ))
        if i == 0:
            print("  ".join("-" * width for width in widths))


def main(argv: "list[str] | None" = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--set", dest="set_name", default=None, help="dev, pilot or test (default: all, which mixes them)")
    ap.add_argument("--per-cell", action="store_true", help="one row per cell and strategy instead of per strategy")
    args = ap.parse_args(argv)

    records, duplicates = load_records(args.folders, args.set_name)
    if not records:
        print("no records")
        return 0
    warning = mixed_runs_warning(records)
    if warning:
        print(warning)
    if duplicates:
        print(f"note: {duplicates} duplicate episode(s) ignored (the same four-tuple in two files)")
    grouped = groups(with_current_categories(records), args.per_cell)
    
    rows = [behaviour_row(label, rs) for label, rs in grouped]
    missing = [row["group"] for row in rows if row["excess"] is None]
    _table("behaviour", [
        ("group", "group", ""), ("n", "n", "d"), ("invalid", "invalid", ".1%"),
        ("writes/ep", "writes", ".1f"), ("reads/ep", "reads", ".1f"),
        ("excess", "excess", "+.1f"), ("revisions/ep", "revisions", ".1f"),
        ("progress", "progress", ".2f"), ("recovered", "recovery", ".1%"),
        ("fired", "fired", "d"), ("scheduled", "scheduled", "d"),
    ], rows)
    if missing:
        print(f"note: no successful episode with a trace in {', '.join(missing)}, so excess writes is '-'")

    _table("budget and time", [
        ("group", "group", ""), ("n", "n", "d"), ("cap hits", "cap_hits", "d"),
        ("step cap", "step_cap", "d"), ("llm calls/ep", "llm_calls", ".1f"),
        ("tokens/ep", "tokens", ",.0f"), ("llm s/ep", "llm_s", ".1f"),
        ("tool s/ep", "tool_s", ".2f"), ("wall s/ep", "wall_s", ".1f"),
    ], [budget_row(label, rs) for label, rs in grouped])
    if all_uncapped(records):
        print("note: every episode ran with --uncapped, so no episode could hit a token or action "
              "cap; the step limit still applies and is counted separately")

    _table("failures (categories recomputed from the traces)", [
        ("group", "group", ""), ("n", "n", "d"), ("success", "success", "d"),
        *[(c.replace("_", " "), c, "d") for c in CATEGORIES], ("uncategorised", "uncategorised", "d"),
        ("stale excl. step cap", "stale_no_step_cap", "d"),
    ], [failure_row(label, rs) for label, rs in grouped])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
