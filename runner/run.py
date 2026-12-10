#AI generated docstring
"""Experiment runner: runs episodes for chosen strategies, models and scenario sets, and saves
one result record per episode.

    python -m runner.run --set pilot --model gemini-flash-lite --per-cell 2 --uncapped
    python -m runner.run --set test --model gemini-flash-lite --runs 1 --shuffle

Choosing what to run (no code edits needed between conditions):
    --set dev|pilot|test   --model KEY...   --strategy react adaptive local_repair
    --lengths 10 20        only these task lengths
    --disruptions 0 3      only these disruption counts (0, 1 or 3)
    --per-cell K           the first K scenarios of each length/disruption combination
    --runs N               N full passes; pass 1 finishes before pass 2 starts

Sharing the work between people on different machines (everyone on the same git commit):
    --shard 2/4            this worker takes every fourth scenario, starting at the second. All
                           strategies of a scenario stay with the same worker, so paired
                           comparisons are never split.
    --worker NAME          writes results/<model>/<set>__<strategy>__NAME.jsonl, so two people
                           never edit the same file and git merges cleanly.

    # four people share the pilot, one shard each
    python -m runner.run --set pilot --model gemini-flash-lite nemotron-120b --uncapped --shard 1/4 --worker ana
    python -m runner.run --set pilot --model gemini-flash-lite nemotron-120b --uncapped --shard 2/4 --worker ben
    # ... shards 3/4 and 4/4 likewise

    # or split by cell: only the 3-disruption cells, only lengths 10 and 20
    python -m runner.run --set pilot --model qwen-27b --disruptions 3 --lengths 10 20 --worker dee

Bookkeeping: an episode is identified by (scenario_id, strategy, model, run). Results go to one
JSONL file per strategy under a per-model folder. Finished episodes are skipped on restart, so an
interrupted run resumes, and an episode that two workers both ran is counted once. Every record
stores the git commit that produced it. The test set refuses to run from a dirty tree or on top
of test results from a different commit (override with `--allow-commit-change`). `--shuffle`
randomises the order, and `--dry-run` lists the work without calling anything.
"""
 
import argparse
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable
 
ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ROOT / "errandworld" / "data" / "scenarios"
RESULTS = ROOT / "results"
# Infrastructure failures are rerun from the start, and the rerun count is recorded. A broken
# reply from the model that comes back on every attempt counts as a model failure on the last one.
MAX_RERUNS = 2
 
 
def load_json(name: str) -> dict[str, Any]:
    return json.loads((ROOT / "configs" / name).read_text())
 
 
def parse_id(scenario_id: str) -> tuple[int, int]:
    """dev_L10_D3_002 -> (10, 3): the task length and the disruption count."""
    _, length, disruptions, _ = scenario_id.split("_")
    return int(length[1:]), int(disruptions[1:])
 
 
def scenario_files(
    set_name: str,
    per_cell: "int | None" = None,
    lengths: "list[int] | None" = None,
    disruptions: "list[int] | None" = None,
    shard: "tuple[int, int] | None" = None,
) -> dict[str, Path]:
    """Scenario id -> file, in id order. Filters apply in this order: lengths and disruptions,
    then the first `per_cell` of each remaining cell, then the shard."""
    found = {p.stem: p for p in sorted((SCENARIOS / set_name).glob("*.json")) if p.stem != "manifest"}
    found = {
        sid: path for sid, path in found.items()
        if (not lengths or parse_id(sid)[0] in lengths) and (not disruptions or parse_id(sid)[1] in disruptions)
    }
    if per_cell is not None:
        taken: dict[tuple[int, int], int] = {}
        kept = {}
        for sid, path in found.items():
            cell = parse_id(sid)
            if taken.get(cell, 0) < per_cell:
                taken[cell] = taken.get(cell, 0) + 1
                kept[sid] = path
        found = kept
    if shard is not None:
        index, count = shard
        found = {sid: found[sid] for position, sid in enumerate(sorted(found)) if position % count == index - 1}
    return found
 
 
def parse_shard(text: str) -> tuple[int, int]:
    try:
        index, count = (int(part) for part in text.split("/"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"--shard wants I/N such as 2/3, got {text!r}") from None
    if not 1 <= index <= count:
        raise argparse.ArgumentTypeError(f"--shard {text}: I must be between 1 and N")
    return index, count
 
 
def token_cap(caps: dict[str, Any], scenario_id: str) -> "int | None":
    length, disruptions = parse_id(scenario_id)
    return caps.get(f"L{length}_D{disruptions}", caps.get(f"L{length}"))
 
#### AI assistance with planning and understanding
def git_state(root: Path = ROOT) -> "tuple[str, bool | None]":
    """(commit, has uncommitted changes). ("unknown", None) outside a git checkout. Changes under
    results/ do not count: the runs themselves write there, so a test set run in steps (or resumed)
    would otherwise refuse to continue after its first step."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=10).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", ".", ":(exclude)results"],
                                    cwd=root, capture_output=True, text=True, timeout=10).stdout.strip())
    except Exception:
        return "unknown", None
    return (commit, dirty) if commit else ("unknown", None)
#####
 
def existing_records(model: str) -> list[dict[str, Any]]:
    """Every record in the model's folder, from every worker's file."""
    return [json.loads(line) for path in sorted((RESULTS / model).glob("*.jsonl")) for line in path.read_text().splitlines() if line.strip()]
 
 
def done_keys(model: str, retry_infra: bool) -> set[tuple[str, str, str, int]]:
    return {
        (r["scenario_id"], r["strategy"], r["model"], r["run"])
        for r in existing_records(model)
        if not (r.get("infrastructure_failure") and retry_infra)
    }
 
 
def make_litellm(model_cfg: dict[str, Any]) -> Any:
    from app.llm import LiteLLM
 
    return LiteLLM(model_cfg["litellm"], temperature=0.0, reasoning_effort=model_cfg.get("reasoning_effort"),
                   max_tokens=model_cfg.get("max_tokens"), extra_body=model_cfg.get("extra_body"))
        
def main(argv: "list[str] | None" = None, make_llm: Callable[[dict[str, Any]], Any] = make_litellm) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", dest="set_name", required=True, choices=["dev", "pilot", "test"])
    ap.add_argument("--model", nargs="+", required=True, help="keys of configs/models.json")
    ap.add_argument("--strategy", nargs="+", default=["react", "adaptive", "local_repair"])
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--lengths", nargs="+", type=int, default=None)
    ap.add_argument("--disruptions", nargs="+", type=int, default=None)
    ap.add_argument("--per-cell", type=int, default=None, help="only the first K scenarios of each cell")
    ap.add_argument("--shard", type=parse_shard, default=None, metavar="I/N")
    ap.add_argument("--worker", default=None, help="your name: results go to files ending __NAME.jsonl")
    ap.add_argument("--uncapped", action="store_true", help="no token cap and no action cap (used to measure typical token usage, and for uncapped reruns)")
    ap.add_argument("--shuffle", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--retry-infra", action="store_true", help="rerun episodes recorded as infrastructure failures")
    ap.add_argument("--allow-commit-change", action="store_true",
                    help="test set only: run from a dirty tree, or resume under a different commit")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
 
    from app.loops.react import model_broken
    from app.orchestrator import RunSpec, run_episode
    from runner.envfile import load_env
 
    load_env()
    models, caps = load_json("models.json"), load_json("caps.json")
    for name in args.model:
        if name not in models:
            ap.error(f"unknown model {name!r}; choose from {[m for m in models if not m.startswith('_')]}")
    scenarios = scenario_files(args.set_name, args.per_cell, args.lengths, args.disruptions, args.shard)
    commit, dirty = git_state()
 
    #AI assistance below to help with structuring and planning
    if args.set_name == "test" and not args.dry_run and not args.allow_commit_change:
        if dirty:
            ap.error("the test set must be run from a clean checkout (commit your changes first), "
                     "or pass --allow-commit-change if you really mean it")
        for model in args.model:
            # Only test records count: the model's pilot and dev results share the folder at their own
            # commits. A record without a set field still counts, so an unknown one blocks rather than slips by.
            others = {r.get("git_commit") for r in existing_records(model) if r.get("set", "test") == "test"} - {None, commit}
            if others:
                ap.error(f"test results for {model} were produced by a different commit ({sorted(others)}); "
                         "mixed code makes the comparison meaningless. Pass --allow-commit-change to override.")
    elif dirty:
        print("note: uncommitted changes in the working tree; records will say git_dirty=true")
 
    total = len(scenarios) * len(args.strategy) * len(args.model) * args.runs
    shard = f" (shard {args.shard[0]}/{args.shard[1]})" if args.shard else ""
    print(f"{len(scenarios)} scenarios{shard} x {len(args.strategy)} strategies x {len(args.model)} models x {args.runs} runs = {total} episodes")
 
    llms: dict[str, Any] = {}
    for run in range(1, args.runs + 1):
        jobs = [(m, sid, s) for m in args.model for sid in scenarios for s in args.strategy]
        if args.shuffle:
            random.Random(f"{args.seed}-{run}").shuffle(jobs)
        done = {m: done_keys(m, args.retry_infra) for m in args.model}
        for model, sid, strategy in jobs:
            if (sid, strategy, model, run) in done[model]:
                continue
            if args.dry_run:
                print(f"would run run={run} {model} {strategy} {sid}")
                continue
            llms.setdefault(model, make_llm(models[model]))
            out_dir = RESULTS / model / "traces" / args.set_name / strategy / f"{sid}__run{run}"
            record: dict[str, Any] = {}
            repeated = True  # every attempt so far ended on a broken reply from the model
            for attempt in range(MAX_RERUNS + 1):
                shutil.rmtree(out_dir, ignore_errors=True)
                spec = RunSpec(
                    scenario_path=str(scenarios[sid]), strategy=strategy, model=model, run=run,
                    token_cap=token_cap(caps, sid), uncapped=args.uncapped, out_dir=str(out_dir),
                    model_config=models[model], broken_reply_is_failure=repeated and attempt == MAX_RERUNS,
                )
                record = run_episode(spec, llm=llms[model], response_format=models[model]["response_format"])
                if not record["infrastructure_failure"]:
                    break
                repeated = repeated and model_broken(record["error"])
            record.update(reruns=attempt, set=args.set_name, git_commit=commit, git_dirty=dirty, worker=args.worker)
            stem = f"{args.set_name}__{strategy}" + (f"__{args.worker}" if args.worker else "")
            path = RESULTS / model / f"{stem}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a") as fh:  # append one line at a time: a crash loses at most one episode
                fh.write(json.dumps(record) + "\n")
            print(f"run={run} {model} {strategy} {sid}: success={record.get('success')} "
                  f"stop={record['stop_reason']} reruns={attempt}")
    return 0
 
 
if __name__ == "__main__":
    sys.exit(main())