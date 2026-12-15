#AI generated docstring
"""Rule-based failure categories, computed from one episode trace.

A failed episode gets exactly one category. The rules are applied in this order, so the
behaviour patterns come first and the ways an episode can be cut off are fallbacks:
    stale_plan_execution > goal_drift > step_cap > budget_exhaustion > other

stale_plan_execution  after a disruption fired, the agent issued a failing write action on the
                      disrupted resource
goal_drift            the agent repeated an identical tool call three times in a row, or took ten
                      consecutive write actions without completing a subgoal
step_cap              the episode hit the step limit (300 model calls, which binds even under
                      --uncapped) without either pattern above. (The FP2 plan filed it under
                      budget_exhaustion; splitting it out is a recorded deviation.)
budget_exhaustion     the episode hit a token or action cap without either pattern above
other                 anything else

Every step-limit stop is still counted by stop reason in the diagnostics tables. A 300-call
episode has many more chances to match the stale-plan rule, so the failures table also reports
stale-plan counts without the step-limit episodes.
"""
 
from typing import Any
 
IDENTICAL_CALLS = 3           # the same tool call this many times in a row counts as drift ...
WRITES_WITHOUT_PROGRESS = 10  # ... as do this many write actions in a row with no subgoal completed
CAP_REASONS = ("token_cap", "action_cap")
  
  
 
def categorize(trace: dict[str, Any]) -> "str | None":
    """None for a success, otherwise one of the five categories."""
    if trace["m5"]["success"]:
        return None
    calls = trace["m2"]
    if _stale_plan(calls, trace["m3"]):
        return "stale_plan_execution"
    if _goal_drift(calls):
        return "goal_drift"
    if trace["m5"]["stop_reason"] == "step_cap":
        return "step_cap"
    if trace["m5"]["stop_reason"] in CAP_REASONS:
        return "budget_exhaustion"
    return "other"
 
 
def _goal_drift(calls: list[dict[str, Any]]) -> bool:
    run = 1
    for prev, cur in zip(calls, calls[1:]):
        same = (prev["tool"], prev["args"]) == (cur["tool"], cur["args"])
        run = run + 1 if same else 1
        if run >= IDENTICAL_CALLS:
            return True
    streak, last_progress = 0, 0
    for call in calls:
        if not call["is_write"]:
            continue
        if call["subgoals_completed"] > last_progress:
            streak, last_progress = 0, call["subgoals_completed"]
        else:
            streak += 1
            if streak >= WRITES_WITHOUT_PROGRESS:
                return True
    return False
 
 
def _stale_plan(calls: list[dict[str, Any]], disruptions: list[dict[str, Any]]) -> bool:
    """After a disruption fired, the agent issued a failing write action on the disrupted resource.

    The disruption log gives each fired disruption's target ("road:a|b", "item:x", "station:s"),
    and the tool-call log gives the resources each call touched in the same format, so matching is
    exact. This rule does not require that an earlier tool result had already revealed the
    disruption: a write that walks into an unseen disruption also counts. A stricter version
    would add that requirement here."""
    targets = {d["target"] for d in disruptions if d.get("fired") and d.get("target")}
    first_fired = next((c["index"] for c in calls if c["disruptions_fired"]), None)
    if first_fired is None or not targets:
        return False
    return any(
        c["is_write"] and not c["ok"] and c["index"] > first_fired and targets & set(c["resources"])
        for c in calls
    )