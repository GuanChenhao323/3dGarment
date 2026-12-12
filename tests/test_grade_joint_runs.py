import grade_joint_runs as g
import pytest


def test_gate_and_scoring(monkeypatch):
    monkeypatch.setattr(g, "interval", lambda a: [(0, 0, 0)] * a.shape[1])
    row = {"rank": 1, "unseen": 0, "changed": dict.fromkeys(g.ORDERS, 0)}
    for arm in g.ORDERS:
        row[arm] = {m: dict.fromkeys(g.BASE + g.EXTRA, 0) for m in g.RULES}
        for m in g.RULES:
            row[arm][m]["generation_rejected"] = 1
    g.check(row, None)
    t, e = g.summarize([row], True)
    assert len(t) == 24 and len(e) == 132 and all(r["tied"] == 1 for r in e)
    row["changed"]["oracle"] = 1
    with pytest.raises(ValueError):
        g.check(row, None)
    row["changed"]["oracle"] = 0
    row["joint"]["program"]["verified"] = 1
    with pytest.raises(ValueError):
        g.check(row, None)
