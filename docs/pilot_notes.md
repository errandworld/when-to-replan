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
