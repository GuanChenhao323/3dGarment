import grade_adjust_metric as m
import pytest


def test_stable_failure_accounting(monkeypatch):
    d = {"rank": 1, "unseen": 1, "status": "limit", "drawings": {}}
    monkeypatch.setattr(m, "interval", lambda x: [(0, 0, 0)] * x.shape[1])
    for full in (False, True):
        fixed = dict(**d, program=dict.fromkeys(m.COLS + m.FINAL, 0))
        row = m.assess(1, d, d, d, None, fixed, full)
        tab, eff = m.summarize([row], full)
        assert len(tab) == 12 and len(eff) == (154 if full else 98)
        assert all(
            t["n"] == 1 and not t["generated"] and not t["verified"] for t in tab
        )
        row["program"]["verified"] = 1
        with pytest.raises(ValueError):
            m.summarize([row], full)
