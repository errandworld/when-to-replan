import json

from metrics.bootstrap import paired_delta
from metrics.cost import cost_per_success, episode_cost
from metrics.diagnostics import (
    all_uncapped, behaviour_row, budget_row, failure_row, groups, trace_summary,
)
from metrics.failure import categorize
from metrics.summarize import deltas
 
 
def rec(sid, strategy, success, **kw):
    return {"scenario_id": sid, "strategy": strategy, "success": success, **kw}
 
 
def test_delta_is_paired_by_scenario():
    rows = [rec(f"s{i}", "adaptive", 1) for i in range(20)] + [rec(f"s{i}", "react", int(i % 2)) for i in range(20)]
    d = paired_delta(rows, n_boot=500)
    assert d["n"] == 20 and abs(d["delta"] - 0.5) < 1e-9
    assert d["ci95"][0] <= d["delta"] <= d["ci95"][1]
 
 
def test_infrastructure_failures_and_unpaired_scenarios_are_left_out():
    rows = [rec("a", "adaptive", 1), rec("a", "react", 0), rec("b", "adaptive", 1),
            rec("c", "adaptive", 0, infrastructure_failure=True), rec("c", "react", 1)]
    assert paired_delta(rows, n_boot=100)["n"] == 1
 
 
def test_cost_prices_cached_and_uncached_input_separately_and_undefined_without_successes():
    prices = {"models": {"m": {"input": 1.0, "cached_input": 0.1, "output": 2.0}}}
    r = {"model": "m", "input_tokens": 1_000_000, "cached_input_tokens": 1_000_000, "output_tokens": 500_000, "success": True}
    assert episode_cost(r, prices) == 1.0 + 0.1 + 1.0
    assert cost_per_success([r, {**r, "success": False}], prices) == (2.1 * 2) / 1
    assert cost_per_success([{**r, "success": False}], prices) is None
    assert episode_cost(r, {"models": {"m": {"input": None, "cached_input": None, "output": None}}}) is None
 
 
def call(i, tool="move", ok=True, write=True, progress=0, args=None, error=None, resources=(), fired=()):
    return {"index": i, "tool": tool, "args": args or {"location": f"x{i}"}, "ok": ok, "error": error, "is_write": write,
            "subgoals_completed": progress, "resources": list(resources), "disruptions_fired": list(fired)}
 
 
def trace(calls, stop="agent_stopped", success=False, disruptions=()):
    return {"m2": calls, "m3": list(disruptions), "m5": {"success": success, "stop_reason": stop}}
 
 
def test_failure_categories_in_the_fixed_order():
    assert categorize(trace([], success=True)) is None
    spin = [call(i, args={"location": "a"}) for i in range(3)]
    assert categorize(trace(spin)) == "goal_drift"
    assert categorize(trace([call(i) for i in range(10)])) == "goal_drift"
    assert categorize(trace([call(0), call(1)], stop="action_cap")) == "budget_exhaustion"
    assert categorize(trace([call(0), call(1)])) == "other"
    stale = [call(0, fired=[0]), call(1, ok=False, error="road_closed", resources=["road:a|b"])]
    d = [{"fired": True, "target": "road:a|b"}]
    assert categorize(trace(stale, stop="action_cap", disruptions=d)) == "stale_plan_execution"  # outranks budget
    assert categorize(trace(stale, stop="step_cap", disruptions=d)) == "stale_plan_execution"  # patterns go first
    assert categorize(trace(spin, stop="step_cap")) == "goal_drift"
    assert categorize(trace([call(0), call(1)], stop="step_cap")) == "step_cap"  # outranks the other caps

# diagnostics 

def episode(sid, strategy, success, **kw):
    """A run record with every field the diagnostics read; a test states only what it varies."""
    return {
        "scenario_id": sid, "strategy": strategy, "success": success, "model": "m", "run": 1,
        "length_level": 10, "disruption_level": 1, "stop_reason": "goal_reached",
        "write_calls": 10, "read_calls": 2, "invalid_write_calls": 0, "revisions": 0,
        "progress_rate": 1.0, "recoverable_disruptions": 1, "recovered_disruptions": 1,
        "disruptions_scheduled": 1, "disruptions_fired": 1, "llm_calls": 5,
        "input_tokens": 100, "cached_input_tokens": 10, "output_tokens": 1,
        "llm_seconds": 1.0, "tool_seconds": 0.1, "wall_clock_s": 2.0,
        "failure_category": None, "caps": {"token_cap": None, "action_cap": 10_000, "uncapped": True},
        **kw,
    }


def test_the_three_paired_comparisons_are_reported():
    rows = ([episode(f"s{i}", "react", 1) for i in range(4)]
            + [episode(f"s{i}", "adaptive", 0) for i in range(4)]
            + [episode(f"s{i}", "local_repair", int(i < 2)) for i in range(4)])
    got = {d["label"]: round(d["delta"], 2) for d in deltas(rows)}
    assert got == {
        "delta(adaptive-react)": -1.0,
        "delta(local_repair-react)": -0.5,
        "repair gap(local_repair-adaptive)": 0.5,
    }


def test_a_comparison_without_a_paired_scenario_is_left_out():
    rows = [episode("s0", "react", 1), episode("s0", "adaptive", 0)]
    assert [d["label"] for d in deltas(rows)] == ["delta(adaptive-react)"]


def test_rates_pool_the_calls_rather_than_averaging_per_episode_rates():
    rows = [episode("s0", "react", 1, write_calls=100, invalid_write_calls=10),
            episode("s1", "react", 1, write_calls=1, invalid_write_calls=1)]
    row = behaviour_row("react", rows)
    assert row["invalid"] == 11 / 101           # not (0.10 + 1.00) / 2
    assert row["n"] == 2 and row["writes"] == 50.5


def test_recovery_is_recovered_over_recoverable_and_infrastructure_failures_are_left_out():
    rows = [episode("s0", "react", 1, recoverable_disruptions=3, recovered_disruptions=1),
            episode("s1", "react", 0, recoverable_disruptions=1, recovered_disruptions=1),
            episode("s2", "react", 0, infrastructure_failure=True, recoverable_disruptions=9,
                    recovered_disruptions=9)]
    row = behaviour_row("react", rows)
    assert row["n"] == 2 and row["recovery"] == 0.5


def test_excess_writes_counts_successes_with_a_trace_and_prefers_the_replanning_reference(tmp_path):
    def trace(name, **summary):
        path = tmp_path / "results" / name / "trace.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"summary": summary}))
        return f"/ran/on/another/machine/results/{name}/trace.json"

    rows = [
        episode("s0", "react", 1, write_calls=14,
                trace_path=trace("a", reference_actions=10, optimal_actions=4)),
        episode("s1", "react", 1, write_calls=12, trace_path=trace("b", optimal_actions=10)),
        episode("s2", "react", 0, write_calls=99, trace_path=trace("c", optimal_actions=1)),
        episode("s3", "react", 1, write_calls=99, trace_path=None),
    ]
    row = behaviour_row("react", rows, root=tmp_path)
    assert row["excess_n"] == 2 and row["excess"] == 3.0   # (14-10) and (12-10), successes only
    assert row["n"] == 4                                    # the others still count everywhere else


def test_a_trace_written_on_another_machine_is_found_under_this_root(tmp_path):
    path = tmp_path / "results" / "x" / "trace.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"summary": {"optimal_actions": 7}}))
    record = {"trace_path": "/Users/someone/dev/when-to-replan/results/x/trace.json"}
    assert trace_summary(record, root=tmp_path) == {"optimal_actions": 7}
    assert trace_summary({"trace_path": None}, root=tmp_path) is None
    assert trace_summary({"trace_path": "/nowhere/at/all.json"}, root=tmp_path) is None


def test_the_step_limit_is_not_counted_as_a_budget_cap():
    rows = [episode("s0", "react", 0, stop_reason="step_cap"),
            episode("s1", "react", 0, stop_reason="token_cap"),
            episode("s2", "react", 0, stop_reason="action_cap"),
            episode("s3", "react", 0, stop_reason="agent_stopped")]
    row = budget_row("react", rows)
    assert row["cap_hits"] == 2 and row["step_cap"] == 1
    assert row["tokens"] == 111.0


def test_an_uncapped_run_is_reported_as_such():
    assert all_uncapped([episode("s0", "react", 1)])
    assert not all_uncapped([episode("s0", "react", 1),
                             episode("s1", "react", 1, caps={"uncapped": False})])
    assert not all_uncapped([])


def test_failure_rows_keep_the_fixed_order_and_account_for_every_episode():
    rows = [episode("s0", "react", 1),
            episode("s1", "react", 0, failure_category="goal_drift"),
            episode("s2", "react", 0, failure_category="stale_plan_execution"),
            episode("s3", "react", 0, failure_category=None)]
    row = failure_row("react", rows)
    assert list(row) == ["group", "n", "success", "stale_plan_execution", "goal_drift", "step_cap",
                         "budget_exhaustion", "other", "uncategorised", "stale_no_step_cap"]
    assert row["success"] == 1 and row["goal_drift"] == 1 and row["uncategorised"] == 1
    assert row["n"] == row["success"] + sum(row[c] for c in
                                            ("stale_plan_execution", "goal_drift", "step_cap",
                                             "budget_exhaustion", "other")) + row["uncategorised"]


def test_groups_are_per_strategy_or_per_cell_in_strategy_order():
    rows = [episode("s0", "local_repair", 1), episode("s0", "react", 1),
            episode("s1", "adaptive", 1, length_level=20, disruption_level=3)]
    assert [label for label, _ in groups(rows, per_cell=False)] == ["react", "adaptive", "local_repair"]
    assert [label for label, _ in groups(rows, per_cell=True)] == [
        "L10_D1 react", "L10_D1 local_repair", "L20_D3 adaptive"]


def test_load_trace_finds_a_trace_recorded_with_a_windows_path(tmp_path):
    from metrics.diagnostics import load_trace
    trace_file = tmp_path / "results" / "m" / "traces" / "pilot" / "react" / "s__run1" / "trace.json"
    trace_file.parent.mkdir(parents=True)
    trace_file.write_text('{"m5": {"success": false}}')
    raw = r"C:\Users\someone\Desktop\errandworld\results\m\traces\pilot\react\s__run1\trace.json"
    assert load_trace({"trace_path": raw}, root=tmp_path) == {"m5": {"success": False}}


def test_stale_plan_count_without_the_step_limit_episodes():
    rows = [episode("s0", "react", 0, failure_category="stale_plan_execution", stop_reason="step_cap"),
            episode("s1", "react", 0, failure_category="stale_plan_execution", stop_reason="agent_stopped")]
    row = failure_row("react", rows)
    assert row["stale_plan_execution"] == 2 and row["stale_no_step_cap"] == 1


def test_stored_labels_are_replaced_by_the_current_rules(tmp_path):
    import json
    from metrics.diagnostics import with_current_categories
    trace_file = tmp_path / "results" / "m" / "traces" / "s0" / "trace.json"
    trace_file.parent.mkdir(parents=True)
    trace_file.write_text(json.dumps(trace([call(0), call(1)], stop="step_cap")))
    rows = [episode("s0", "react", 0, stop_reason="step_cap", failure_category="budget_exhaustion",
                    trace_path=str(trace_file)),
            episode("s1", "react", 0, failure_category="goal_drift", trace_path=str(tmp_path / "gone.json")),
            episode("s2", "react", 1, failure_category=None)]
    out = with_current_categories(rows, root=tmp_path)
    assert [r["failure_category"] for r in out] == ["step_cap", None, None]
