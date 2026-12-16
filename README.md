# When Is Replanning Worth It?

**ErrandWorld** is a controlled testbed for studying when LLM agents benefit from explicit, revisable
plans. It varies two things independently, task length and plan-invalidating disruptions, so the
difficulty of _long_ tasks can be separated from the difficulty of a _changing_ environment.

Built for CS6983 (Agentic AI), Group 8.

## The question

Agents that plan ahead can fail in two different ways. A long task strains the agent's ability to
keep a plan coherent. A disruption (a station goes offline, an item is gone, a route closes) breaks a
plan that was fine when it was written. Most benchmarks mix these together. ErrandWorld pulls them apart
so we can ask: **when does it pay to revise the plan, and when is it wasted effort?**

We compare three control loops, each given the same tools, prompts, and budgets:

| Strategy                | What the agent does                                                                                                                                                    |
| ----------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **ReAct**               | Thinks and picks one action at a time, with no explicit plan.                                                                                                          |
| **Adaptive replanning** | Writes a plan, executes it, and rewrites the remaining plan when a rule-based checker sees a step fail or a precondition break.                                        |
| **Local repair**        | Writes a plan once, then only repairs the single failing step, under a hidden cap of the solver's minimum plus 2 actions. Runs in every cell as a reference condition. |

The control loop is the one thing that changes. Model, scenario, tools, and budgets are held fixed.

## How the experiment is set up

- **Tasks.** Errand scenarios on small maps: pick things up, move between locations, use stations,
  drop things off. Each scenario has a task length (10, 20, or 30 steps in the optimal plan) and a
  disruption level (0, 1, or 3 disruptions). Length and disruptions together define nine cells.
- **Ground truth.** A deterministic simulator and an A\* solver give the provably optimal plan for every
  scenario, so success and efficiency are measured against a known answer rather than a judge model.
- **Disruptions.** Each one fires on job progress, strictly on the reference trajectory, and targets a
  resource the remaining jobs need. The agent only learns about one by calling a tool.
- **Models.** Three models from three families, to see whether results hold beyond one model:
  Gemini Flash-Lite (small, proprietary), Nemotron 120B (large, open-weight), and Qwen 27B (mid-size,
  open-weight, run locally through Ollama).
- **Budgets.** A token cap set at 1.5x the median ReAct usage for each length level, and an action cap
  of 2x the optimal plan plus 5, counting write actions only (move, pick, drop, use).
- **Datasets.** 45 development, 45 pilot, and 270 test scenarios. The test set is meant to be run once,
  on a frozen commit.

## How it works

- The **ErrandWorld server** runs as its own MCP process, one per episode, so the agent can only reach
  the world through seven tool calls: `move`, `look`, `pick`, `drop`, `use`, `status`, `read_map`.
- A **shadow simulator** inside the orchestrator checks goal completion and enforces the caps.
- A **trace logger** writes one `trace.json` per episode with five kinds of record:
  M1 token use and latency per LLM call, M2 every tool call and whether it was valid, M3 each
  disruption's scheduled and fired time, M4 every plan version and repair or replan event, and M5 the
  final outcome and failure category.
- All metrics are computed afterwards from these traces. Nothing is hand-collected.

More detail on the simulator itself is in [errandworld/ARCHITECTURE.md](errandworld/ARCHITECTURE.md).

## Repository layout

```
errandworld/     the simulator, solver, generator, scenarios, and the MCP server
  errandworld/     package: world, tools, solver, disruptions, episode, wire.py, server.py
  data/            maps, scenarios (dev 45, pilot 45, test 270), validation reports
  scripts/         generate and validate datasets, play a scenario by hand
  tests/           simulator tests
app/             the agent side: loops, planner, checker, executor, LiteLLM, MCP client
  orchestrator.py  runs one episode: server + shadow + budget + loop + trace
  prompts/         environment.md (the rules sheet), react.md, plan_*.md
runner/          the experiment runner and the token-cap derivation
metrics/         failure categories, bootstrap, cost, per-cell summary
configs/         models.json, caps.json, prices.json
results/         per-model JSONL records and traces (pilot results are committed)
tests/           agent-side, runner, and end-to-end tests
docs/            reports, final analysis, change log, prompt revisions, pilot notes
```

## Quick start

Requires Python 3.11 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp example.env .env                # then add your API keys; never commit .env
python -m runner.preflight         # checks that everything is ready; fix any FAIL line first
pytest                             # agent side and end-to-end tests
```

The simulator has its own tests and install: `cd errandworld && pip install -e ".[dev]" && pytest`.
A full simulator run takes about a minute; one slow solver test only runs with
`ERRANDWORLD_FULL_SOLVER_TESTS=1`.

### Try a scenario yourself

You see exactly what an agent sees. Disruptions are only revealed when the episode ends.

```bash
cd errandworld
python scripts/play.py --list dev          # list scenario ids in a set
python scripts/play.py dev_L20_D1_003      # interactive; type 'help' for commands
```

### Run the experiment

```bash
python -m runner.preflight --model gemini-flash-lite --live   # three tiny real calls to check the model works
python -m runner.run --set pilot --model gemini-flash-lite --per-cell 2 --uncapped --dry-run   # preview
python -m runner.run --set pilot --model gemini-flash-lite --per-cell 2 --uncapped            # run
python -m runner.derive_caps --models gemini-flash-lite qwen-27b   # 1.5x median ReAct tokens -> configs/caps.json
python -m metrics.summarize results/gemini-flash-lite          # success, replanning advantage with CI, cost
python -m metrics.repair_stats results/gemini-flash-lite       # how often local repair's hidden cap bit
python -m metrics.diagnostics results/gemini-flash-lite        # behaviour, budget and failure categories
python -m metrics.recovery results/gemini-flash-lite           # recovery cost per recovered disruption
python -m metrics.analysis results/* --set test               # the frozen analysis: H1-H4, mixed model, all tables
```

The final test-set analysis that the report quotes, with its command and commit, is in
[`docs/analysis/`](docs/analysis/README.md).

Strategy (`--strategy react adaptive local_repair`), model, scenario set, and number of runs are all
command-line options. An interrupted run resumes where it stopped, because finished
(scenario, strategy, model, run) combinations are skipped.

### Test set: run order

Everyone runs from the frozen tag, so all test results come from the same code:

```bash
git fetch --tags && git checkout test-freeze
```

Run the three kinds of run in this order. Finished (scenario, strategy, model, run) combinations
are skipped whatever their caps, so the run numbers are what keep them apart:

```bash
python -m runner.run --set test --model <model>                                   # main: run 1, capped
python -m runner.run --set test --model <model> --per-cell 5 --runs 3             # repeat: runs 2-3, capped
python -m runner.run --set test --model <model> --per-cell 5 --runs 4 --uncapped  # uncapped: run 4
```

Running the uncapped command first would take run 1, and the main run would then be skipped.

New results under `results/` do not count as uncommitted changes, so the later steps and any
resume still run. Do not commit anything until all three steps are done: a commit moves HEAD off
the tag, and the runner then refuses to continue because the results so far came from another
commit. When they are done, commit the results on a new branch and open a PR.

### Splitting a run across machines

Use `--shard 1/4` through `--shard 4/4` with a `--worker NAME`. Each worker writes its own results
file, so the files merge in git without conflicts, and an episode run twice is counted once. Everyone
must be on the same commit. The test set refuses to run from a dirty tree or on top of results from a
different commit.

## Data

Scenarios and maps are generated from fixed seeds and checked into the repo.

```bash
cd errandworld
python scripts/generate_maps.py --check                     # committed maps match their seeds
python scripts/generate_datasets.py --verify --set all      # scenario files and manifests are intact
python scripts/validate_datasets.py --set all --workers 6   # solver, replay, and oracle checks
```
