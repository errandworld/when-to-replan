"""Recovery cost: what an agent spent getting back on track after each disruption it recovered.

    python -m metrics.recovery results/gemini-flash-lite --set pilot
    python -m metrics.recovery results/* --set pilot --per-cell

For every fired disruption that affected a job and was recovered (m5 `recovered` is True), the
recovery stretch runs from the tool call that fired it (m3 `step`) to the first later tool call
that completed a subgoal of an affected job (m2 `subgoal_events`). Over that stretch:

    writes   write actions issued after the firing call, up to and including the completing one
             (failed writes count: they were spent)
    tokens   input, cached input and output tokens of the model calls made after the firing call
             and before the completing call ran

FP2 also subtracts the solver's optimum for the same stretch. The traces do not log that optimum
(m3 has only the optimum for the whole remaining task, before and after the disruption), so this
is the simplified measure the team agreed on: raw writes and tokens, no subtraction.

A model call's place in the tool-call log comes from m1 `tool_calls_before`. Traces written
before that field existed are placed by inference: in ReAct, one tool call per reply when the two
logs line up (otherwise tokens are left out); in the plan loops, a revision's calls follow the
call that triggered it, and the initial plan comes before any write, so it is never in a stretch.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

from metrics.diagnostics import ROOT, _table, groups, load_trace
from metrics.summarize import load_records


def llm_positions(trace: dict[str, Any]) -> "list[int | None]":
    """For each model call, the number of tool calls made before it, or None if unknown."""
    m1 = trace.get("m1") or []
    if all(c.get("tool_calls_before") is not None for c in m1):
        return [c["tool_calls_before"] for c in m1]
    plans = (trace.get("m4") or {}).get("plans") or []
    if not plans:  # ReAct: each reply made one tool call, if the logs agree on that
        n_tools = len(trace.get("m2") or [])
        if len(m1) - n_tools in (0, 1):
            return list(range(len(m1)))
        return [None] * len(m1)
    positions: "list[int | None]" = [None] * len(m1)
    revisions = (trace["m4"].get("revisions") or [])
    trigger_of = {r["plan_version"]: r["trigger"]["call_index"] for r in revisions}
    for plan in plans:
        if plan["kind"] == "initial":
            pos = 0
        else:
            index = trigger_of.get(plan["version"])
            pos = None if index is None else index + 1
        for i in plan.get("llm_calls") or []:
            if 0 <= i < len(positions):
                positions[i] = pos
    return positions


def recovery_costs(trace: dict[str, Any]) -> list[dict[str, Any]]:
    """One entry per recovered disruption, in the order they fired."""
    calls = trace.get("m2") or []
    m1 = trace.get("m1") or []
    positions = llm_positions(trace)
    recovered = {r["disruption"] for r in (trace.get("m5") or {}).get("recovery") or [] if r.get("recovered")}
    out = []
    for d in trace.get("m3") or []:
        if d["index"] not in recovered or d.get("step") is None:
            continue
        fired_at, affected = d["step"], set(d.get("affected_jobs") or [])
        end = next(
            (c["index"] for c in calls
             if c["index"] > fired_at and any(e.get("job_id") in affected for e in c.get("subgoal_events") or [])),
            None,
        )
        if end is None:
            continue
        writes = sum(1 for c in calls if fired_at < c["index"] <= end and c.get("is_write"))
        if any(p is None for p in positions):
            tokens = None
        else:
            tokens = sum(
                c["input_tokens"] + c["cached_input_tokens"] + c["output_tokens"]
                for c, p in zip(m1, positions) if fired_at < p <= end
            )
        out.append({
            "disruption": d["index"], "type": d.get("type"), "affected_jobs": sorted(affected),
            "fired_at": fired_at, "ended_at": end, "writes": writes, "tokens": tokens,
        })
    return out


def recovery_row(group: str, records: list[dict[str, Any]], root: Path = ROOT) -> dict[str, Any]:
    """Means over recovered disruptions (not over episodes), in finished episodes with a trace."""
    entries, missing = [], 0
    for r in records:
        if r.get("infrastructure_failure") or not r.get("recovered_disruptions"):
            continue
        trace = load_trace(r, root)
        if trace is None:
            missing += 1
            continue
        entries += recovery_costs(trace)
    writes = [e["writes"] for e in entries]
    tokens = [e["tokens"] for e in entries if e["tokens"] is not None]
    return {
        "group": group,
        "recovered": len(entries),
        "writes": sum(writes) / len(writes) if writes else None,
        "tokens": sum(tokens) / len(tokens) if tokens else None,
        "tokens_n": len(tokens),
        "missing_traces": missing,
    }


COLUMNS = [
    ("group", "group", ""), ("recovered", "recovered", "d"), ("writes/recovery", "writes", ".1f"),
    ("tokens/recovery", "tokens", ",.0f"), ("with tokens", "tokens_n", "d"),
    ("no trace", "missing_traces", "d"),
]


def main(argv: "list[str] | None" = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--set", dest="set_name", default=None, help="dev, pilot or test (default: all, which mixes them)")
    ap.add_argument("--per-cell", action="store_true", help="one row per cell and strategy instead of per strategy")
    args = ap.parse_args(argv)

    records, _ = load_records(args.folders, args.set_name)
    if not records:
        print("no records")
        return 0
    _table("recovery cost (raw, no solver subtraction)", COLUMNS,
           [recovery_row(label, rs) for label, rs in groups(records, args.per_cell)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
