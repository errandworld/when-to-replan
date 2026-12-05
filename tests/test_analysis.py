import json

import numpy as np
import pytest

from metrics import analysis
from metrics.analysis import (
    boot_stat, h1, h2, h3, h4, holm, p_equivalence, scenario_diffs, split_runs, term,
)
from metrics.recovery import llm_positions, recovery_costs


# --- recovery cost --------------------------------------------------------------------------

def tcall(i, write=True, jobs=(), fired=()):
    return {"index": i, "is_write": write, "subgoal_events": [{"job_id": j} for j in jobs],
            "disruptions_fired": list(fired)}


def llm(before=None, tokens=10):
    entry = {"input_tokens": tokens, "cached_input_tokens": 0, "output_tokens": 0}
    if before is not None:
        entry["tool_calls_before"] = before
    return entry


def recovery_trace(m1, m4=None):
    # call 1 fires disruption 0, which affects job_a; job_b's subgoal at 2 does not end the
    # stretch; job_a's next subgoal is at call 4
    m2 = [tcall(0), tcall(1, fired=[0]), tcall(2, jobs=["job_b"]), tcall(3, write=False), tcall(4, jobs=["job_a"]),
          tcall(5)]
    m3 = [{"index": 0, "type": "closed_road", "fired": True, "step": 1, "affected_jobs": ["job_a"]},
          {"index": 1, "type": "moved_item", "fired": False, "step": None, "affected_jobs": []}]
    m5 = {"recovery": [{"disruption": 0, "recovered": True}, {"disruption": 1, "recovered": None}]}
    return {"m1": m1, "m2": m2, "m3": m3, "m4": m4 or {"plans": [], "revisions": []}, "m5": m5}


def test_recovery_cost_counts_writes_and_tokens_over_the_stretch():
    # model calls sent after 0..6 tool calls; those after call 1 and before call 4 ran: 2, 3, 4
    t = recovery_trace([llm(b, tokens=10 * (b + 1)) for b in range(6)])
    [entry] = recovery_costs(t)
    assert (entry["fired_at"], entry["ended_at"]) == (1, 4)
    assert entry["writes"] == 2                      # calls 2 and 4; call 3 is a read
    assert entry["tokens"] == 30 + 40 + 50


def test_recovery_cost_writes_exclude_reads_and_the_firing_call():
    t = recovery_trace([llm(b) for b in range(6)])
    t["m2"][2]["is_write"] = False
    assert recovery_costs(t)[0]["writes"] == 1      # only call 4 is a write after call 1


def test_unrecovered_or_unended_disruptions_have_no_cost():
    t = recovery_trace([llm(b) for b in range(6)])
    t["m5"]["recovery"][0]["recovered"] = False
    assert recovery_costs(t) == []
    t = recovery_trace([llm(b) for b in range(6)])
    t["m2"][4]["subgoal_events"] = []
    assert recovery_costs(t) == []


def test_old_react_traces_assume_one_tool_call_per_reply():
    assert llm_positions({"m1": [llm(), llm(), llm()], "m2": [tcall(0), tcall(1)]}) == [0, 1, 2]
    assert llm_positions({"m1": [llm()], "m2": [tcall(0), tcall(1), tcall(2)]}) == [None]


def test_old_plan_traces_place_revisions_after_their_trigger():
    m4 = {"plans": [{"version": 0, "kind": "initial", "llm_calls": [0]},
                    {"version": 1, "kind": "rewrite", "llm_calls": [1, 2]}],
          "revisions": [{"plan_version": 1, "trigger": {"call_index": 2}}]}
    assert llm_positions({"m1": [llm(), llm(), llm()], "m2": [], "m4": m4}) == [0, 3, 3]


# --- data and statistics --------------------------------------------------------------------

def rec(sid, strategy, success, model="m", L=10, D=0, run=1, uncapped=False, **kw):
    return {"scenario_id": sid, "strategy": strategy, "success": success, "model": model,
            "length_level": L, "disruption_level": D, "run": run, "caps": {"uncapped": uncapped},
            "input_tokens": 1000, "cached_input_tokens": 0, "output_tokens": 100, **kw}


def test_runs_are_split_by_caps_not_run_number():
    rs = [rec("a", "react", 1), rec("a", "react", 1, run=2), rec("a", "react", 1, run=3, uncapped=True)]
    parts = split_runs(rs)
    assert [len(parts[k]) for k in ("main", "repeat", "uncapped")] == [1, 1, 1]


def test_scenario_diffs_pair_within_each_model_then_average_models():
    rs = [rec("s", "adaptive", 1, model="m1"), rec("s", "react", 0, model="m1"),
          rec("s", "adaptive", 1, model="m2"), rec("s", "react", 1, model="m2"),
          rec("t", "adaptive", 1, model="m1"),                       # unpaired: left out
          rec("u", "adaptive", 0, model="m1", infrastructure_failure=True), rec("u", "react", 1, model="m1")]
    assert scenario_diffs(rs, "adaptive", "react") == {(10, 0): [0.5]}


def test_holm_steps_down():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": None})
    assert adj["a"] == pytest.approx(0.03) and adj["c"] == pytest.approx(0.06) and adj["b"] == pytest.approx(0.06)
    assert adj["d"] is None


def test_equivalence_p_is_small_only_inside_the_margin():
    assert p_equivalence(np.zeros(1000)) < 0.01
    assert p_equivalence(np.full(1000, 0.2)) == 1.0


def test_boot_stat_resamples_each_group():
    s = boot_stat({"a": [1.0] * 10, "b": [0.0] * 10}, lambda m: m["a"] - m["b"], n_boot=200)
    assert s["estimate"] == 1.0 and s["ci95"] == (1.0, 1.0) and s["n"] == 20


def design(delta_by_cell, n=8):
    """Records where adaptive succeeds and ReAct succeeds in a share of scenarios per cell."""
    rs = []
    for (L, D), react_rate in delta_by_cell.items():
        for i in range(n):
            sid = f"L{L}_D{D}_{i}"
            rs.append(rec(sid, "adaptive", 1, L=L, D=D))
            rs.append(rec(sid, "react", int(i < react_rate * n), L=L, D=D))
    return rs


def test_h1_h2_h3_read_the_right_cells():
    # ReAct succeeds everywhere at 0 disruptions and in half the scenarios at 3
    rs = design({(10, 0): 1.0, (10, 3): 0.5, (30, 0): 1.0, (30, 3): 0.5})
    r1, r2, r3 = h1(rs, 300), h2(rs, 300), h3(rs, 300)
    assert r1["pooled"]["estimate"] == pytest.approx(0.5) and set(r1["per_length"]) == {"L10", "L30"}
    assert r2["pooled"]["estimate"] == 0.0 and r2["p"] < 0.05
    assert r3["length"] == 30 and r3["pooled"]["estimate"] == pytest.approx(0.25)


def test_h4_ratio_at_list_and_caching_price():
    prices = {"models": {"m": {"input": 1.0, "cached_input": 0.1, "output": 0.0}}}
    rs = []
    for i in range(6):
        rs.append(rec(f"s{i}", "adaptive", 1, L=30, input_tokens=1_000_000, cached_input_tokens=0))
        rs.append(rec(f"s{i}", "react", 1, L=30, input_tokens=1_000_000, cached_input_tokens=1_000_000))
    out = h4(rs, prices, n_boot=200)
    assert out["list"]["estimate"] == pytest.approx(0.5)      # 1M vs 2M input at full price
    assert out["caching"]["estimate"] == pytest.approx(1 / 1.1)
    assert out["list"]["p"] < 0.05


def test_mixed_model_finds_the_interaction_terms():
    pytest.importorskip("statsmodels")
    rs = design({(10, 0): 1.0, (10, 3): 0.25, (30, 0): 1.0, (30, 3): 0.25}, n=12)
    fit = analysis.fit_mixed(rs, three_way=False)
    assert fit and not fit.get("error")
    t1 = term(fit, "[T.adaptive]", "C(disruptions)[T.3]")
    assert t1 is not None and t1["coef"] > 0


def test_main_runs_end_to_end(tmp_path, capsys):
    folder = tmp_path / "m"
    folder.mkdir()
    rs = design({(10, 0): 1.0, (10, 3): 0.5, (30, 0): 1.0, (30, 3): 0.5})
    for r in rs:
        r["set"] = "test"
    rs += [{**r, "run": 2} for r in rs[:8]]
    (folder / "test__all__w.jsonl").write_text("\n".join(json.dumps(r) for r in rs) + "\n")
    out_json = tmp_path / "a.json"
    assert analysis.main([str(folder), "--n-boot", "200", "--no-regression", "--json", str(out_json)]) == 0
    text = capsys.readouterr().out
    assert "=== hypotheses" in text and "repeat runs" in text
    result = json.loads(out_json.read_text())
    assert result["counts"] == {"main": 64, "repeat": 8, "uncapped": 0}
    assert result["pooled"]["h1"]["pooled"]["estimate"] == pytest.approx(0.5)
