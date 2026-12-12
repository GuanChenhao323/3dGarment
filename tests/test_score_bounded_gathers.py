import pytest
import score_bounded_gathers as g


def test_rejected(monkeypatch):
    monkeypatch.setattr(g, "interval", lambda a: [(0, 0, 0)] * a.shape[1])
    d = {"rank": 1, "status": "limit"}
    draw = {"rank": 1, "kind": "generation_rejected"}
    old = {"rank": 1, "unseen": 1}
    gate = None
    for full in (False, True):
        for m in ("program", "measured", "equal"):
            old[m] = dict.fromkeys(g.KEYS + (g.FINAL if full else ()), 0)
            old[m]["generation_rejected"] = 1
        row = g.evaluate(d, d, draw, d, old, None, full, gate)
        g.check_item(row, gate)
        tab, effects, types = g.summarize([row], full)
        assert len(tab) == 10 and all(v["generation_rejected"] == 1 for v in tab)
        assert all(v["tied"] == 1 for v in effects + types)
        gate = row
    with pytest.raises(ValueError):
        g.evaluate(d, d, draw, {"rank": 2}, old, None, False, None)


def test_mechanism():
    a = {"verified": 1, "cut_directed": 1, "exact_verified": 0}
    b = dict.fromkeys(a, 0)
    data = [
        {"kind": "ratio", "program": a, "measured": b},
        {"kind": "location", "program": b, "measured": a},
    ]
    result = g.mechanism(data)
    assert result[0]["higher"] == 1 and result[3]["lower"] == 1
    with pytest.raises(ValueError):
        g.mechanism([dict(data[0], kind="unknown")])


def test_guard():
    v = dict.fromkeys(g.KEYS, 0)
    v["valid"] = 1
    row = dict(kind="same", **{m: dict(v) for m in g.METHODS})
    g.check_item(row, None)
    row["program"]["over"] = 1
    with pytest.raises(ValueError):
        g.check_item(row, None)
    row["kind"] = "direction"
    row["measured"]["verified"] = 1
    with pytest.raises(ValueError):
        g.check_item(row, None)
