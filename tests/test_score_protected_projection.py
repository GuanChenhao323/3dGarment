import pytest
import score_protected_projection as g


def test_independent_credit():
    ops = [["seam_equal", ("a", i), ("b", i)] for i in range(5)]
    truth = [["gather", b, a, 1.2] for _, a, b in ops[:4]]
    row = g.attribution(ops, truth, set(range(5)), {0, 1}, {1, 2})
    assert row == {
        "added": 5,
        "unmatched": 1,
        "rescued": 1,
        "still_bad": 1,
        "broken": 1,
        "retained": 1,
    }
    with pytest.raises(ValueError):
        g.attribution(ops, truth + truth, set(), set(), set())


def test_all_rejected(monkeypatch):
    monkeypatch.setattr(g, "interval", lambda x: [(0, 0, 0)] * x.shape[1])
    a = {"status": "limit", "rank": 1, "paths": {}}
    score = {"rank": 1, "unseen": 1, "labels": [], "bad": {}}
    for k in g.ALL[:4]:
        score[k] = dict.fromkeys(g.KEYS + g.EXTRA, 0)
        score[k]["generation_rejected"] = 1
        score["bad"][k] = []
    v = g.evaluate(a, a, a, score, a, a, None, [])
    tables = g.tables([v])
    assert len(tables["summary"]) == 14 and all(
        r["generation_rejected"] == 1 for r in tables["summary"]
    )
    assert all(not t["valid"] for t in tables["flow"])
    with pytest.raises(ValueError):
        g.evaluate(a, a, a, score, a, dict(a, rank=2), None, [])
