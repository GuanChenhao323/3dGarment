import pytest
import score_metric_factorial as f


def test_paired_denominator(monkeypatch):
    monkeypatch.setattr(f, "interval", lambda x: [(0, 0, 0)] * x.shape[1])
    d = {
        "rank": 1,
        "status": "limit",
        "unseen": 1,
        "drawings": {},
        "equal": {"generated": 0},
    }
    for full in (False, True):
        v = f.assess(1, d, d, d, d, None, full)
        tab, effects = f.summarize([v], full)
        assert all(t["generated"] == t["verified"] == 0 and t["n"] == 1 for t in tab)
        assert len(effects) == (198 if full else 126)
        v["program"]["verified"] = 1
        with pytest.raises(ValueError):
            f.summarize([v], full)
