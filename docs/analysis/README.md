# Final analysis

These are the numbers the FP4 report quotes. Quote from here, not from `metrics.summarize` or
`metrics.diagnostics` on `--set test`: those pool the main, repeat and uncapped runs.

| | |
|---|---|
| Command | `python -m metrics.analysis results/* --set test --json analysis.json` |
| Commit | `ab0b190` (main after PR #41) |
| Date | 2026-12-15 |
| Bootstrap | 10,000 resamples, seed 0 (the default), so a rerun gives the same numbers |
| Environment | Python 3.12.7, statsmodels 0.15.0, numpy 2.5.5 |

Files:

- `test_ab0b190.txt`: the printed output (hypotheses pooled and per model, mixed models,
  secondary prediction, repeat-run agreement, diagnostics for the main and uncapped runs)
- `test_ab0b190.json`: the same results as structured data, for building the report's tables

## Results against the hypotheses

The hypotheses, as stated in FP2 Section 4.1:

- **H1 (RQ1).** The advantage of adaptive replanning over ReAct will grow with disruption count,
  reaching at least 10 percentage points at three disruptions per episode, averaged across task
  lengths.
- **H2 (RQ1).** With zero disruptions, adaptive replanning and ReAct will succeed at rates within
  5 percentage points of each other.
- **H3 (RQ2).** The advantage of adaptive replanning over ReAct will grow with task length,
  reaching at least 10 percentage points on the longest tasks, at every disruption level including
  zero.
- **H4 (RQ3).** On long tasks, adaptive replanning will have a lower cost per successful episode
  than ReAct.

Δ is adaptive replanning's success rate minus ReAct's, paired per scenario (FP2 Section 4.1,
Table 4). Brackets are 95% bootstrap CIs. p values are Holm-corrected over H1-H4. All numbers
come from the main run unless noted.

How pooling weights the models: each scenario's Δ is the mean over the models that ran it, and
scenarios are then weighted equally. gemini and nemotron ran 12 of the 30 scenarios per cell and
qwen ran all 30, so qwen carries about 73% of every pooled Δ and gemini and nemotron about 13%
each. The pooled cost ratio (H4) and the mixed model are likewise dominated by qwen's episodes.
For comparison, averaging the three per-model results with equal weight gives H1 −0.02, H2 −0.06
and H3 −0.05.

| | Hypothesis (FP2) | Supported if | Result (pooled) | Verdict |
|---|---|---|---|---|
| H1 (RQ1) | Δ grows with disruptions, by at least +10 points from 0 to 3 | interaction significant, change ≥ +10 with CI excluding 0 | change −0.19 [−0.30, −0.07]; interaction −1.08, p 0.0004 | **Not supported**: significant, but in the opposite direction |
| H2 (RQ1) | Δ within ±5 points at 0 disruptions | CI inside ±0.05 | +0.04 [−0.03, +0.12], p 0.88 | **Not supported**: the CI is wider than the margin, so equivalence is not shown |
| H3 (RQ2) | Δ grows with length, at least +10 points at L30, at every disruption level, capped and uncapped | interaction significant, Δ at L30 ≥ +10 with CI excluding 0, in both runs | Δ at L30 −0.01 [−0.12, +0.10]; uncapped −0.09 [−0.38, +0.18]; p 0.88 | **Not supported**: no length effect |
| H4 (RQ3) | Lower cost per success than ReAct on long tasks | CI of the cost ratio below 1, at list price and with caching | L30 ratio 0.24 [0.18, 0.31] at list price, 0.27 [0.20, 0.35] with caching; p 0.0004 | **Supported** |

Per model:

| Model | H1 change in Δ | H2 Δ at D0 | H3 Δ at L30 | H4 ratio (list / caching) | Supported |
|---|---|---|---|---|---|
| gemini-flash-lite | −0.08 [−0.31, +0.14] | −0.08 [−0.17, +0.00] | −0.17 [−0.33, +0.00] | 0.59 [0.39, 0.94] / 0.90 [0.60, 1.41] | none (H4 p 0.052; the caching CI crosses 1) |
| nemotron-120b | +0.25 [+0.06, +0.47] | −0.17 [−0.33, +0.00] | +0.03 [−0.08, +0.14] | 0.15 [0.07, 0.28] / 0.22 [0.11, 0.41] | H4 (H1 goes the predicted way, p 0.11 after Holm) |
| qwen-27b | −0.22 [−0.34, −0.10] | +0.08 [+0.00, +0.16] | −0.01 [−0.12, +0.10] | 0.18 [0.13, 0.24] / 0.18 [0.13, 0.24] | H4 (H1 significant in the opposite direction) |

### Answers to the research questions

The research questions, as stated in FP2 Section 4.1:

- **RQ1 (Disruption).** Holding task length fixed, does the success-rate advantage of adaptive
  replanning over ReAct increase as the number of plan-invalidating disruptions increases?
- **RQ2 (Length).** Holding the number of disruptions fixed, does the success-rate advantage of
  adaptive replanning over ReAct increase as task length increases?
- **RQ3 (Cost).** At matched token budgets, does adaptive replanning achieve a lower cost per
  successful episode than ReAct?

Answers:

- **RQ1 (disruption).** No. Adaptive replanning's advantage over ReAct does not grow with
  disruptions in any model. Pooled, it shrinks (−0.19 from D0 to D3, mostly at L20 and L30), but
  that estimate is mostly qwen (−0.22, significant). gemini leans the same way (−0.08, not
  significant) and nemotron the other way (+0.25, not significant after correction), so the
  direction is not consistent across models: with equal model weights the change is −0.02.
  The plan loops also end an episode when the plan runs out (see below), which removes
  adaptive successes mostly at D3, so this result is a lower bound for adaptive, not evidence
  that replanning copes worse with disruptions.
- **RQ2 (length).** No. Δ at L30 is about zero in the capped run (−0.01) and the uncapped run
  (−0.09, wide CI), so a plan does not help more on longer tasks.
- **RQ3 (cost).** Yes. At L30, adaptive replanning costs about a quarter of ReAct per successful
  episode (0.24 at list price), for every model except gemini, where it is cheaper at list price
  but not with caching. It uses far fewer tokens: about 16k per episode at D0 against ReAct's
  144k.

In short, adaptive replanning is much cheaper but not more reliable. For qwen, it also falls
further behind ReAct as disruptions pile up, but part of that comes from how the plan loops
stop (below).

### Secondary prediction (descriptive, not tested)

FP2 predicted that local repair would track adaptive replanning at one disruption, fall behind at
three, and use the fewest tokens at zero. The data do not match:

- Repair gap (local repair − adaptive): −0.13 [−0.19, −0.07] at D0, +0.06 [−0.02, +0.15] at D1,
  +0.24 [+0.16, +0.34] at D3. Local repair tracks adaptive at D1 but pulls *ahead* at D3, the
  opposite of the prediction.
- Tokens per episode at D0: ReAct 144k, adaptive 16k, local repair 31k. Adaptive uses the fewest,
  not local repair.

### Things to keep in mind when reading these

- **The plan loops stop when the plan runs out.** Adaptive replanning and local repair call the
  model again only when a step fails or a precondition is contradicted. When the last step of a
  plan succeeds, the episode ends as `agent_stopped`, even if the goal is not reached. FP2 says
  an episode runs until the goal is reached or a cap is hit, so this is a deviation from the
  protocol. It was already visible in the pilot but went into the freeze unchanged, and there
  was no time to fix and rerun. Plans often run out because the model ends a plan with a read
  (`look`, `read_map`) to plan the rest later, or leaves a job out; neither triggers a revision.
  In the main run, 204 of adaptive's 249 failures end this way (161 with a read as the last
  step; 130 of the 145 failures at D3), and 95 of local repair's 240. ReAct is not affected.
  Letting these episodes continue could only add successes, so the rule biases the comparison
  against the plan strategies, most at D3, which bears directly on H1 and RQ1.
- Caps bind mostly on ReAct: in the main run, 214 ReAct episodes hit a token or action cap,
  against 128 for local repair and 34 for adaptive. The uncapped run is too small (1 per cell for
  gemini and nemotron) to say how much of the gap the caps explain.
- Most adaptive failures are labelled stale plans (194 of 249), and ReAct's split between stale
  plans (108) and goal drift (106). The stale-plan rule does not require that the disruption was
  already visible, and the plan loops find a disruption through a failing call, so this label
  overstates staleness for them. 171 of the 194 are episodes where the plan ran out.
- 89 of adaptive's 249 failures (36%) stopped after at most two model calls. These are not the
  planner giving up: in only 2 did the model return an empty plan; in the other 87 the plan ran
  out as above. Local repair has 36 such stops.
- qwen has the largest sample (30 per cell vs 12) and its repeat runs gave the same outcome on every
  scenario. nemotron's outcomes changed between runs of the same scenario, so its capped-vs-uncapped
  differences mix cap effects with sampling noise.

## Data

| Model | Main (run 1, capped) | Repeat (capped) | Uncapped | Results from |
|---|---|---|---|---|
| gemini-flash-lite | 324 (12 per cell) | none | 27 (run 2, 1 per cell) | `test-freeze` (fb896f1) |
| nemotron-120b | 324 (12 per cell) | none | 27 (run 2, 1 per cell) | `test-freeze-2` (08367b1) |
| qwen-27b | 810 (30 per cell) | 270 (runs 2-3, 5 per cell) | 135 (run 4, 5 per cell) | `test-freeze` (fb896f1) |

1,917 episodes in all, with no infrastructure failures left. nemotron's 8 infrastructure
failures were rerun with `--retry-infra`, and the loader keeps the good record. Runs are split
by `caps.uncapped`, not by run number.

## Rules in force at this commit

- Failure categories are recomputed from the traces (PR #39), in the order
  stale_plan_execution > goal_drift > step_cap > budget_exhaustion > other. The stored labels in
  the results files are not used.
- Prices in `configs/prices.json`: gemini from before the test runs; nemotron and qwen were added
  after them, dated 2026-12-15 (PR #40).

If the analysis is rerun after a fix, add a new pair of files named after that commit and keep
this one, so the difference stays visible.
