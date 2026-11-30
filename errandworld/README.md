# ErrandWorld: the simulator

> This is the simulator package. For the project overview, the agent harness, and how to run the
> experiment, see the [root README](../README.md).

CS6983 Final Project, Group 8.

ErrandWorld is a deterministic text-based errand simulator. See [ARCHITECTURE.md](ARCHITECTURE.md)
for its design.

## Setup

Requires Python 3.11+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Play a scenario by hand

```bash
python scripts/play.py --list dev                 # scenario ids in a set
python scripts/play.py dev_L20_D1_003             # interactive; type 'help' for commands
python scripts/play.py dev_L20_D1_003 --trace runs/playthroughs/me.json
```

You see exactly what an agent sees; disruptions are revealed only when the episode ends. Record
findings in `docs/playthrough_notes.md` (use dev scenarios only).

## Data

```bash
python scripts/generate_maps.py          # regenerate data/maps/*.json (2 dev + 5 test maps)
python scripts/generate_maps.py --check  # verify committed maps match their seeds
python scripts/generate_datasets.py --set all --workers 6   # 45 dev, 45 pilot, 270 test scenarios
python scripts/generate_datasets.py --verify --set all      # re-check scenario files and manifests
python scripts/validate_datasets.py --set all --workers 6  # solver, replay, and oracle checks
```

## Tests

`pytest` runs the suite (~40 s). The solver is checked against exhaustive brute-force search on
random micro-worlds; `ERRANDWORLD_FULL_SOLVER_TESTS=1 pytest tests/test_solver.py` runs the full
500-seed sweep (~4 min).
