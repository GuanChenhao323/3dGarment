import free_pair_readout as f
import pytest


def test_projection_cache(monkeypatch):
    calls = []

    def attempt(p, ops, turn, tight):
        calls.append((turn, tight))
        return len(calls)

    monkeypatch.setattr(f, "attempt", attempt)
    gather = [["gather", ["a", 0], ["b", 0], 1.5]]
    res = f.project(
        {
            "program": gather,
            "measured": gather,
            "margin": gather,
            "equal": [["seam_equal", ["a", 0], ["b", 0]]],
        },
        None,
    )
    assert res == {"program": 1, "measured": 1, "margin": 2, "equal": 3}
    assert calls == [(True, True), (True, False), (True, False)]


def test_limits_and_gate(monkeypatch):
    monkeypatch.setattr(f, "interval", lambda x: [(0, 0, 0)] * x.shape[1])
    d = {"rank": 1, "status": "limit"}
    a = f.evaluate(1, d, d, d, None, 1)
    b = f.evaluate(1, d, d, d, None, 1, a)
    for row, full in ((a, False), (b, True)):
        table, diffs = f.report([row], full)
        assert len(table) == 12
        assert len(diffs) == (120 if full else 80)
        assert all(
            v["generation_rejected"] == v["n"] == 1 and v["verified"] == 0
            for v in table
        )
        assert all(v["tied"] == 1 for v in diffs)
    a["equal"]["verified"] = 1
    with pytest.raises(ValueError):
        f.report([a], False)
    with pytest.raises(ValueError):
        f.evaluate(1, d, dict(d, rank=2), d, None, 1)
