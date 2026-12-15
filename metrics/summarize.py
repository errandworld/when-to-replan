"""Per-cell summary of results: success rate, replanning advantage, cost.
 
Three paired comparisons, per cell and pooled over every cell: adaptive against ReAct, local
repair against ReAct, and the repair gap between those two. At two scenarios per cell every
per-cell interval runs to the edge of [-1, +1], so read the pooled block at the bottom.
 
    python -m metrics.summarize results/gemini-flash-lite --set pilot
    python -m metrics.summarize results/*  --set pilot        # several models pooled
 
Reads every worker's JSONL file in the folders. An episode that two workers both ran is counted
once (the first copy) and reported, so merged results never double-count.
"""
from __future__ import annotations
 
import argparse
import json
from collections import defaultdict
from pathlib import Path
 
from metrics.bootstrap import paired_delta
from metrics.cost import cost_per_success, load_prices

STRATEGIES = ("react", "adaptive", "local_repair")
COMPARISONS = (
    ("adaptive", "react", "delta(adaptive-react)"),
    ("local_repair", "react", "delta(local_repair-react)"),
    ("local_repair", "adaptive", "repair gap(local_repair-adaptive)"),
)

RUN_GROUPS = ("main", "repeat", "uncapped")


def run_group(r: dict) -> str:
    """Same rule as metrics.analysis.split_runs (kept in sync by a test)."""
    if (r.get("caps") or {}).get("uncapped"):
        return "uncapped"
    return "main" if r.get("run", 1) == 1 else "repeat"


def run_group_counts(records: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for r in records:
        g = run_group(r)
        counts[g] = counts.get(g, 0) + 1
    return {g: counts[g] for g in RUN_GROUPS if g in counts}


def mixed_runs_warning(records: list[dict]) -> str | None:
    counts = run_group_counts(records)
    if len(counts) < 2:
        return None
    parts = ", ".join(f"{g} {n}" for g, n in counts.items())
    return (f"warning: records from more than one run group are mixed together ({parts}); "
            "pooled numbers are not the frozen analysis, use `python -m metrics.analysis` "
            "for final results\n")
 

# read files, skip blank lines, filter by set, drop dublicates with a "seen" set of (scenario_id, strategy, model, run) four-tuples. 
# Returns the records and the number of duplicates dropped.
def load_records(folders: list[Path], set_name: "str | None") -> "tuple[list[dict], int]":
    records, seen_ok, flagged, duplicates = [], set(), {}, 0
    for folder in folders:
        for path in sorted(folder.glob("*.jsonl")):
            for line in path.read_text().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if set_name and r.get("set") != set_name:
                    continue
                key = (r["scenario_id"], r["strategy"], r["model"], r["run"])
                if key in seen_ok:
                    duplicates += 1
                    continue
                if r.get("infrastructure_failure"):
                    flagged.setdefault(key, r)  # fallback only: a real record for this key replaces it
                    continue
                seen_ok.add(key)
                records.append(r)
    # keep a flagged record only when no real record exists for its key
    records += [r for k, r in flagged.items() if k not in seen_ok]
    return records, duplicates
 
 
def deltas(records: list[dict]) -> list[dict]:
    """The three paired comparisons with their bootstrap intervals. One that no scenario has both
    strategies for is left out rather than reported as zero."""
    out = []
    for a, b, label in COMPARISONS:
        d = paired_delta(records, a=a, b=b)
        if d["delta"] is not None:
            out.append({"label": label, **d})
    return out


def _strategy_rows(label: str, records: list[dict], prices: dict) -> None:
    for strategy in STRATEGIES:
        sub = [r for r in records if r["strategy"] == strategy]
        if not sub:
            continue
        ok = [r for r in sub if not r.get("infrastructure_failure")]
        rate = sum(bool(r["success"]) for r in ok) / len(ok) if ok else float("nan")
        cps = cost_per_success(ok, prices)
        print(f"{label:8} {strategy:13} {len(ok):>3} {rate:>8.2f} "
              f"{len(sub) - len(ok):>6} {'undefined' if cps is None else f'{cps:.4f}':>10}")


def _delta_rows(records: list[dict]) -> None:
    for d in deltas(records):
        print(f"{'':8} {d['label']} = {d['delta']:+.2f}  "
              f"95% CI [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]  (n={d['n']})")


def main(argv: "list[str] | None" = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--set", dest="set_name", default=None, help="dev, pilot or test (default: all, which mixes them)")
    args = ap.parse_args(argv)
 
    records, duplicates = load_records(args.folders, args.set_name)
    if not args.set_name and len({r.get("set") for r in records}) > 1:
        print("warning: records from more than one set are mixed together; pass --set\n")
    warning = mixed_runs_warning(records)
    if warning:
        print(warning)
    if duplicates:
        print(f"note: {duplicates} duplicate episode(s) ignored (the same four-tuple in two files)\n")
    prices = load_prices()
    cells: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for r in records:
        cells[(r["length_level"], r["disruption_level"])].append(r)
    print(f"{'cell':8} {'strategy':13} {'n':>3} {'success':>8} {'infra':>6} {'$/success':>10}")
    for (length, disruptions), rs in sorted(cells.items()):
        _strategy_rows(f"L{length}_D{disruptions}", rs, prices)
        _delta_rows(rs)
    if len(cells) > 1:
        print()
        _strategy_rows("all", records, prices)
        _delta_rows(records)
    return 0
 
 
if __name__ == "__main__":
    raise SystemExit(main())