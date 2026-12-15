import json
from metrics.summarize import load_records

def _rec(**kw):
    base = {"scenario_id": "pilot_L30_D3_004", "strategy": "react",
            "model": "nemotron-120b", "run": 1}
    base.update(kw)
    return base

def _write(tmp_path, recs):
    p = tmp_path / "pilot__react__x.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in recs) + "\n")

def test_good_rerun_beats_earlier_flagged_line(tmp_path):
    _write(tmp_path, [_rec(infrastructure_failure=True, success=False),
                      _rec(infrastructure_failure=False, success=True)])
    records, _ = load_records([tmp_path], None)
    assert len(records) == 1 and records[0]["success"] is True

def test_flagged_kept_when_no_real_record(tmp_path):
    _write(tmp_path, [_rec(infrastructure_failure=True, success=False)])
    records, _ = load_records([tmp_path], None)
    assert len(records) == 1 and records[0]["infrastructure_failure"] is True