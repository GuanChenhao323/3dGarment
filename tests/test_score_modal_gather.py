import pytest
import score_modal_gather as g


def test_controls(monkeypatch):
    monkeypatch.setattr(g, "interval", lambda x: [(int(x.sum()), 0, 0)])
    ops = [
        ("gather", 1, 2, 1.1),
        ("gather", 2, 1, 1.25),
        ("ease", 1, 2, 1.1),
        ("equal", 1, 2),
    ]
    assert g.split(ops) == ["mode", "other", "ordinary", "ordinary"]
    row = {
        "labels": g.split(ops),
        "bad": {
            "equal": [0],
            "program": [1],
            "measured": [],
            "modal_program": [0, 1],
            "modal_measured": [],
        },
    }
    v = g.contrasts([row])
    assert len(v) == 15
    assert v[0]["fixed"] == 1 and v[0]["ppm"] == 1 and v[0]["harmed"] == 0
    assert v[7]["fixed"] == 0 and v[7]["harmed"] == 1 and v[7]["ppm"] == -1
    assert v[-1]["matched"] == 2 and v[-1]["fixed"] == 0


def test_fallback():
    old = {"paths": {"program": 2}, "reuse": {"measured": "equal"}}
    history = {"paths": {"equal": 1}}
    modal = {"paths": {"measured": 3}}
    assert [g.steps(m, old, history, modal) for m in g.METHODS] == [1, 2, 1, 1, 3]


def test_reject(monkeypatch):
    monkeypatch.setattr(g, "interval", lambda x: [(0, 0, 0)] * x.shape[1])
    d = {"rank": 1, "status": "limit"}
    for full in (False, True):
        prev = {
            "rank": 1,
            "unseen": 1,
            "equal": dict.fromkeys(g.KEYS + (g.FINAL if full else ()), 0),
        }
        prev["equal"]["generation_rejected"] = 1
        v = g.evaluate(d, None, d, d, d, prev, d, None, full)
        scores, comp, seams = g.report([v], full)
        assert len(scores) == 10 and all(x["generation_rejected"] == 1 for x in scores)
        assert all(x["tied"] == 1 for x in comp)
        assert all(x["matched"] == 0 for x in seams)
        with pytest.raises(ValueError):
            g.evaluate(d, None, d, d, d, prev, dict(d, rank=2), None, full)
