# Pilot notes

FP3 asks for a pilot that exercises the harness end to end before the test runs, and
`runner/derive_caps.py` takes the FP4 token caps from it (1.5 x median ReAct usage). One section
per run, newest last, so that what each run does and does not support stays on the record.

## 2026-11-28 gemini-flash-lite, 2 scenarios per cell

```bash
python -m runner.run --set pilot --model gemini-flash-lite --per-cell 2 --uncapped --worker yuyao
```

54 episodes: 18 scenarios (the first two of each cell) x 3 strategies x 1 run, at commit 5383200,
model version `gemini-3.5-flash-lite`. $4.88, 161 minutes, 11.4M uncached input + 9.0M cached
input + 0.5M output tokens; 44% of the input hit the cache.

### What held

No infrastructure failures, no dirty working tree, one commit across all 54 records, and the three
strategies of a scenario share a fingerprint, so the paired bootstrap compares runs of the same
world. One episode was rerun. Success falls monotonically along both independent variables, with
no cell at the floor or the ceiling:

| | 0 | 1 | 3 | all |
|---|---|---|---|---|
| **L10** | 1.00 | 1.00 | 0.83 | 0.94 |
| **L20** | 1.00 | 0.50 | 0.50 | 0.67 |
| **L30** | 0.83 | 0.67 | 0.33 | 0.61 |
| **all** | 0.94 | 0.72 | 0.56 | |

### Results

| strategy | success | cost | $/success | LLM calls/episode |
|---|---|---|---|---|
| react | 0.83 | $1.41 | 0.094 | 73 |
| local_repair | 0.72 | $3.01 | 0.232 | 29 |
| adaptive | 0.67 | $0.47 | 0.039 | 4 |

Paired over the 18 scenarios: delta(adaptive - react) = -0.167 (1 win, 4 losses, 13 ties),
delta(local_repair - react) = -0.111 (1 win, 3 losses, 14 ties). At n=2 every per-cell interval
runs to the edge of [-1, +1], so neither sign means anything yet.

Stop reasons: 40 goal_reached, 12 agent_stopped, 2 step_cap. Failures categorise as 12
stale_plan_execution, 1 goal_drift, 1 other.

### Findings

1. **An empty model reply is scored as an agent failure.** In `pilot_L20_D1_000` react the fourth
   call returned no content and no tool call; `run_react` reads that as the agent stopping, so the
   episode ends with 0 write calls and progress 0.0, categorised `other`. One reply in 1915 calls,
   but it halves react's success in that cell and it is the 4,920-token outlier that distorts the
   cell's cap.

2. **`MAX_STEPS = 300` binds in the D3 cells, so the run is not uncapped.** `pilot_L20_D3_000` and
   `pilot_L30_D3_001` react both stopped at 300 LLM calls after about 25 minutes. `--uncapped`
   clears the token and action caps only; the step limit in `app/orchestrator.py` always applies,
   and `metrics/failure.py` files the result under `stale_plan_execution` with real failures.

3. **`agent_stopped` means two different things.** In react it is a reply with no tool call; in the
   plan loops it is a plan that ran out before the goal. 11 of the 12 are the latter.

4. **The disruption count is what was scheduled, not what fired.** 9 episodes fired fewer
   disruptions than scheduled, mostly 2 of 3, with `reason: "not_reached"` in M3: a disruption
   hangs on a step the agent never reached. D3 cells therefore hold some D2 episodes.

5. **Local repair pays for its revisions without buying success.** 502 repairs, 449 of them at the
   hidden cap, 120 truncated, 720 plan steps cut; `pilot_L30_D3_000` alone revised 138 times. It
   takes 62% of the run's cost and still trails react.

### What this run does not support

The token caps. Per cell the median is the mean of two episodes, and the two differ by up to 27x:

| cell | ReAct tokens | 1.5 x median |
|---|---|---|
| L10_D0 | 23361, 25141 | 36377 |
| L10_D1 | 58456, 59666 | 88592 |
| L10_D3 | 91452, 143624 | 176307 |
| L20_D0 | 139695, 191994 | 248767 |
| L20_D1 | 4920, 150005 | 116194 |
| L20_D3 | 179694, 4917830 | 3823143 |
| L30_D0 | 133034, 312561 | 334197 |
| L30_D1 | 172777, 661190 | 625476 |
| L30_D3 | 417100, 4673090 | 3817643 |

L20_D1 comes out tighter than L20_D0, which inverts the confound D8 warns about, and it is the
empty reply from finding 1 that pulls it down. The two D3 caps rest on the truncated episodes from
finding 2 and are too large to bind at all. Caps need the remaining 27 scenarios, and findings 1
and 2 fixed first, or they will be set from artefacts.

### Open

- Decide whether an empty reply is an infrastructure failure, and what a `step_cap` stop counts as.
- The remaining 27 scenarios: about $7.33 and 4 hours at this run's rates.
- nemotron and qwen are unrun; qwen returns its output in `reasoning_content` and replies empty.

## 2026-11-30 qwen-27b, development check, L10, 1 scenario per cell

> These records now sit under `qwen-27b-think` (thinking on); see the 2026-12-02 section.

```bash
python -m runner.run --set dev --model qwen-27b --lengths 10 --per-cell 1 --uncapped
```

Not a pilot: a check that qwen runs through all three loops before it is run at scale. 9 episodes,
the first L10 scenario of D0, D1 and D3 under all three strategies, one run each, at commit
671ca0e. `ollama/qwen3.8:27b` (Ollama digest `aaee06c39dcf`, Q4_K_M) on Ollama 0.40.16 and
LiteLLM 1.110.2, run locally on an Apple M5 Max (48 GB). Settings as committed in
`configs/models.json`: `response_format: "json"`, thinking at the model's default level (medium),
and the 32768-token context Ollama chose when it loaded the model. 589k input + 83k output tokens,
none cached; output includes the thinking. 30.5 minutes of model time, which is all the wall time.

### What held

All 9 reached the goal, with no infrastructure failures, no reruns and no divergences. Over 150 LLM
calls there were no empty replies: every ReAct call made exactly one tool call, and no plan needed
its retry. The empty `content` in the open item above did not reproduce here: the answer comes back
in `content` and the thinking in `reasoning_content`, and a reply that calls a tool has empty
content but a tool call, as it should. The largest single prompt was 7.6k tokens, well inside the
context.

| cell | react | adaptive | local_repair |
|---|---|---|---|
| L10_D0 | 12 calls, 78 s | 1 call, 36 s | 1 call, 33 s |
| L10_D1 | 18 calls, 78 s | 2 calls, 41 s | 2 calls, 29 s |
| L10_D3 | 99 calls, 850 s | 7 calls, 336 s | 8 calls, 348 s |

Local repair made 7 repairs in L10_D3, none truncated by the hidden cap.

### What this run does not support

Success rates: one scenario per cell, only at L10, on the development set. Timing for the full
qwen pilot either, except as a warning: one L10_D3 ReAct episode took 14 minutes, so the 135 pilot
episodes will take many hours locally, longer still if any reaches the 300-call step limit.

### Open

- Pin qwen before the pilot: the model digest in `pinned_version`, the thinking level, and whether
  plans use `response_format: "schema"` like the other two models. With `"json"` the plan schema is
  only described in the prompt, not enforced by decoding.

## 2026-12-01 qwen-27b, pilot, ReAct only, 5 scenarios per cell

> These records now sit under `qwen-27b-think` (thinking on); see the 2026-12-02 section.

```bash
python -m runner.run --set pilot --model qwen-27b --strategy react --uncapped --worker caoyu
```

The ReAct third of the qwen pilot: all 45 pilot scenarios (L10/L20/L30 x D0/D1/D3, 5 each), one
run, uncapped, at commit de69534 with a clean tree. Same model and software as the development
check above (`aaee06c39dcf`, Q4_K_M, Ollama 0.40.16, LiteLLM 1.110.2, Apple M5 Max), thinking at
the model default (medium). This time the context was pinned with
`launchctl setenv OLLAMA_CONTEXT_LENGTH 32768` before Ollama started, and `ollama ps` showed 32768;
the largest single prompt was 9.6k tokens. 6.59M input + 1.38M output tokens, none cached. 9.3
hours of model time, which is all the wall time. ReAct calls tools directly, so the open
`response_format` question does not touch this run; adaptive and local repair wait for it.

### What held

All 45 reached the goal, with no infrastructure failures, no reruns and no divergences. None
reached the 300-call step limit (the most was 133), and none of the 1,938 LLM calls returned zero
output tokens. 1.9% of write calls were invalid. 58 of the 60 scheduled disruptions fired, and the
agent recovered from all 49 that could be recovered from.

| cell | success | LLM calls, median (max) | model time, median (max) | invalid writes |
|---|---|---|---|---|
| L10_D0 | 5/5 | 12 (14) | 1.1 min (1.5 min) | 0 |
| L10_D1 | 5/5 | 16 (133) | 1.6 min (24.3 min) | 1 |
| L10_D3 | 5/5 | 41 (58) | 4.7 min (7.3 min) | 5 |
| L20_D0 | 5/5 | 27 (31) | 4.8 min (8.9 min) | 0 |
| L20_D1 | 5/5 | 34 (117) | 10.2 min (25.8 min) | 5 |
| L20_D3 | 5/5 | 56 (103) | 18.5 min (60.4 min) | 8 |
| L30_D0 | 5/5 | 41 (44) | 19.9 min (24.3 min) | 0 |
| L30_D1 | 5/5 | 43 (65) | 19.9 min (24.1 min) | 4 |
| L30_D3 | 5/5 | 51 (83) | 15.4 min (25.1 min) | 6 |

Success hides the cost: a successful episode made 11.0 more write calls than the oracle on
average. The outliers wander rather than fail. `pilot_L10_D1_002` made 97 write calls against an
optimum of 11, 91 of them valid moves back and forth between the same few locations, before it
finished the task.

### What this run does not support

A comparison between strategies, since only ReAct has run. A comparison with gemini-flash-lite
either: on the 18 scenarios its pilot also ran under ReAct, gemini reached the goal in 15 and qwen
in all 18, but that is 18 episodes, and gemini ran at an earlier commit (5383200).

### Open

- The qwen settings above are still the provisional ones. If the group pins a thinking level other
  than the default or a different digest, these 45 episodes have to be rerun; a `response_format`
  change does not affect them.
- Adaptive and local repair (90 episodes) are not run yet. At this run's pace, expect roughly 16
  hours of model time for them locally.

## 2026-12-02 qwen-27b-think, pilot, adaptive and local repair; qwen-27b now runs without thinking

```bash
python -m runner.run --set pilot --model qwen-27b --strategy adaptive local_repair --uncapped --worker caoyu
```

The other two thirds of the qwen pilot with thinking on, so the thinking-on pilot is complete at
135 episodes. 90 episodes, one run, uncapped, at commit c0d269d with a clean tree: plans with
`response_format: "schema"`, thinking at the model default, the same model, software and pinned
32768-token context as the ReAct run, and nothing else using the model. The run stopped after 88
episodes when the terminal running it closed; the last two (`pilot_L30_D3_004` under both
strategies) were run afterwards from the same commit. 8.5 hours of model time (adaptive 2.7,
local repair 5.8), which is all the wall time.

### What held

No infrastructure failures, reruns or divergences, and no step-limit hits. Over the 135-episode
pilot:

| strategy | success | invalid writes | excess writes | revisions/ep | recovered | LLM calls/ep | tokens/ep | model time/ep |
|---|---|---|---|---|---|---|---|---|
| react | 45/45 | 1.9% | +11.0 | 0.0 | 100.0% | 43.1 | 177k | 12.4 min |
| adaptive | 30/45 | 3.0% | +3.8 | 2.2 | 38.6% | 3.2 | 22k | 3.6 min |
| local_repair | 44/45 | 2.4% | +14.5 | 6.7 | 98.0% | 7.8 | 66k | 7.8 min |

Paired over all 45 scenarios: adaptive − react = −0.33 (95% CI [−0.47, −0.20]), local repair −
react = −0.02 ([−0.07, 0.00]), local repair − adaptive = +0.31 ([+0.18, +0.44]). Adaptive's losses
sit in D3 (success 0.20, 0.40 and 0.00 at L10, L20 and L30); 14 of its 15 failures are classed as
stale plan execution, an upper bound under the current rule, and one as other. Local repair's
hidden cap applied to 296 of its 302 repairs and cut 45 of them (15%), 178 steps in 18 episodes.

Local repair's one failure, `pilot_L20_D3_004`, is a loop error: a plan request and its retry both
came back with empty content after 8,281 and 5,602 output tokens, all of it thinking. That is 2 of
the 494 plan calls, and the first empty reply seen from qwen.

### qwen-27b is now thinking off

The group decided to run qwen without thinking, as gemini-flash-lite runs by default. From this
commit `qwen-27b` sets `reasoning_effort: "none"`, which LiteLLM sends to Ollama as `think: false`.
Every earlier qwen run had thinking on, so all 144 of those records (this pilot's 135 and the 9 of
the development check) moved to `results/qwen-27b-think/`, a reference key that is not part of the
experiment. In the records and their traces only `model` (now `qwen-27b-think`) and `trace_path`
changed; `git_commit` and the `model_config` they ran with are as recorded. On the same tool-call
request, thinking off returned 12 output tokens and no reasoning against 44 tokens and 123
characters of reasoning with it on, and `preflight --live` passes.

### What this run does not support

Anything about qwen without thinking, which has not run yet, including its timing. A comparison
with gemini-flash-lite, which runs without thinking.

### Open

- Rerun the 135-episode qwen pilot under `qwen-27b` (thinking off).
- Pin the qwen digest (`aaee06c39dcf`) in `pinned_version`.

## 2026-12-02 qwen-27b, pilot, thinking off, all three strategies

```bash
python -m runner.run --set pilot --model qwen-27b --uncapped --worker caoyu                                    # at 99a068b, ReAct kept
python -m runner.run --set pilot --model qwen-27b --strategy adaptive local_repair --uncapped --worker caoyu  # at ab83c1c
```

The qwen pilot with thinking off (`reasoning_effort: "none"`): all 45 pilot scenarios under each
strategy, one run, uncapped, 135 episodes. It used the same model, software and pinned
32768-token context as the thinking-on runs, and nothing else was using the model. The two halves
ran at different commits, both from a clean tree:

- **ReAct at 99a068b (#17).**
- **Adaptive and local repair at ab83c1c.** This commit adds #18, which makes the plan schema
  require `reasoning` before `steps`, and #19, which caps each qwen reply at 8,192 output tokens.

Neither change reaches ReAct. ReAct does not use the plan schema, and its largest reply was 36
tokens, so the limit never applied. The pilot set allows mixed commits.

6.9 hours of model time in total: ReAct 3.0, adaptive 1.2, local repair 2.8. That is all of the
wall time. Input and output tokens:

| strategy | input | output |
|---|---|---|
| ReAct | 62.3M | 0.11M |
| adaptive | 0.36M | 0.20M |
| local repair | 1.31M | 0.42M |

None of the input was cached. The largest single prompt was 26.4k tokens (ReAct).

The first run of the plan strategies, at 99a068b, was discarded. The schema then required only
`steps`, and constrained decoding writes required fields first, so qwen had to commit to its steps
before any reasoning:

- 40 of 45 episodes per strategy began with `"steps": []`;
- each strategy succeeded once;
- no plan reply began with its reasoning.

Those records are kept locally and not committed. #18 fixed the order. For comparison, 17 of 18
gemini adaptive replies also began with `steps`.

### What held

There were no infrastructure failures, reruns or divergences, and no LLM call returned zero output
tokens.

| strategy | success | invalid writes | excess writes | revisions/ep | recovered | LLM calls/ep | tokens/ep | model time/ep |
|---|---|---|---|---|---|---|---|---|
| react | 26/45 | 0.9% | +14.4 | 0.0 | 44.7% | 148.2 | 1,388k | 4.0 min |
| adaptive | 25/45 | 3.7% | +9.8 | 1.3 | 23.5% | 2.4 | 13k | 1.5 min |
| local_repair | 33/45 | 3.4% | +15.0 | 4.3 | 75.6% | 5.7 | 38k | 3.7 min |

Paired over all 45 scenarios (95% CI):

| comparison | difference | 95% CI |
|---|---|---|
| adaptive − react | −0.02 | [−0.18, +0.11] |
| local repair − react | +0.16 | [−0.02, +0.33] |
| local repair − adaptive | +0.18 | [+0.02, +0.33] |

Success by cell (react / adaptive / local repair):

| | D0 | D1 | D3 |
|---|---|---|---|
| L10 | 1.00 / 1.00 / 1.00 | 0.60 / 0.80 / 1.00 | 0.40 / 0.00 / 0.80 |
| L20 | 1.00 / 1.00 / 1.00 | 0.60 / 0.60 / 0.40 | 0.40 / 0.00 / 0.60 |
| L30 | 0.60 / 1.00 / 0.60 | 0.40 / 0.60 / 0.80 | 0.20 / 0.00 / 0.40 |

- **ReAct** no longer finishes everything. 18 of its 19 failures ran into the 300-call step
  limit. Of all 19, 13 are classed as goal drift and 6 as stale plan execution. Its token count
  per episode comes from those long histories.
- **Adaptive** fails every D3 episode. 17 of its 20 failures are classed as stale plan execution,
  an upper bound under the current rule, and 3 as other.
- **Local repair** failed 12 times: 6 stale plan execution, 5 other, 1 goal drift. Its hidden cap
  applied to 172 of its 193 repairs and cut 65 of them (38%), 545 steps in 26 episodes.

25 replies hit the 8,192-token limit, each after 139 to 202 seconds:

- **adaptive**: 5 replies in 3 episodes, all of which failed;
- **local repair**: 20 replies in 15 episodes. 10 of these episodes still reached the goal after
  the planner's retry, and 4 ended as loop errors.

All of these are model failures, recorded as such. Without the limit, each of these replies would
have run until the context filled or hit LiteLLM's 600 s timeout, and a timeout is recorded as an
infrastructure failure. The probe for #18 had one of those.

### Thinking on vs off (reference only)

| strategy | success, thinking on | success, thinking off | model time/ep, on | model time/ep, off |
|---|---|---|---|---|
| react | 45/45 | 26/45 | 12.4 min | 4.0 min |
| adaptive | 30/45 | 25/45 | 3.6 min | 1.5 min |
| local_repair | 44/45 | 33/45 | 7.8 min | 3.7 min |

These are not paired runs of one change. The thinking-on plan strategies ran with the old schema
(steps first, reasoning in the hidden thinking) and without the output limit.

### What this run does not support

- **A comparison with gemini-flash-lite.** Its adaptive and local repair pilot is being rerun on
  the reasoning-first schema.
- **Firm conclusions.** This is one run of 5 scenarios per cell. Only the local repair − adaptive
  interval excludes zero, and only just.
- **Claims about how often qwen loops outside this pilot.** The 25 cut replies are this run's
  count at temperature 0.

### Open

- Gemini's 36 adaptive and local repair pilot episodes, rerun on the reasoning-first schema.
- Pin the qwen digest (`aaee06c39dcf`) in `pinned_version`.
