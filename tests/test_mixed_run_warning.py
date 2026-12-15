from metrics import analysis
from metrics.summarize import mixed_runs_warning, run_group_counts


def rec(run=1, uncapped=False, caps="default"):
    if caps == "default":
        caps = {"uncapped": True} if uncapped else {"uncapped": False}
    return {"run": run, "caps": caps}


def test_run1_capped_only_no_warning():
    assert mixed_runs_warning([rec(), rec()]) is None


def test_repeat_run_warns_with_counts():
    msg = mixed_runs_warning([rec(), rec(), rec(run=2)])
    assert msg and "main 2" in msg and "repeat 1" in msg


def test_uncapped_warns():
    msg = mixed_runs_warning([rec(), rec(run=2, uncapped=True)])
    assert msg and "uncapped 1" in msg


def test_missing_run_and_none_caps_counts_as_main():
    assert run_group_counts([{"caps": None}, {}]) == {"main": 2}


def test_empty_records_no_warning():
    assert mixed_runs_warning([]) is None


def test_agrees_with_analysis_split_runs():
    sample = [rec(), rec(run=2), rec(run=3), rec(run=2, uncapped=True), {"caps": None}]
    expected = {g: len(v) for g, v in analysis.split_runs(sample).items() if v}
    assert run_group_counts(sample) == expected