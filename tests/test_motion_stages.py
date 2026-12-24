from types import SimpleNamespace

import pytest

from experiments.structure import motion_stages as m


def test_stages(monkeypatch):
    p = SimpleNamespace(stitches=[0, 1])
    monkeypatch.setattr(m, "residual", lambda p, x: x)
    monkeypatch.setattr(m, "isolated", lambda p, x: ([], [1] if max(x) > 42 else []))
    monkeypatch.setattr(m.reach, "feasible", lambda p, x: (max(x) <= 12, None))
    assert m.measure(None, [], True)["missing"] == 1
    assert m.measure(p, [0, 3], True)["pass"] == 1
    a = m.measure(p, [3, 3.25], True)
    assert a["witness"] == 1 and a["excess_um"] == 250 and a["over"] == 1
    assert m.measure(p, [0, 15], True)["joint_block"] == 1
    assert m.measure(p, [0, 43], True)["single_block"] == 1
    assert m.measure(p, [0, 43], False)["single_block"] == 0
    with pytest.raises(ValueError):
        m.measure(p, [1], True)
    with pytest.raises(ValueError):
        m.measure(p, [1, float("inf")], True)


def test_transitions_include_failures():
    def record(ok):
        a = m.measure(None, [], True)
        b = {**a, "witness": 1, "missing": 0}
        return {
            "neutral": b if ok else a,
            "linked": b,
            "projected": {**a, "pass": 1, "missing": 0},
        }

    rows = [
        {"rank": i, "scores": {k: record(i > 10 or k == "shared") for k in m.src.ARMS}}
        for i in range(1, 501)
    ]
    t = m.tables(rows)
    c = t["motion_stages_pairs.csv"][0]
    assert c["gain"] == 10 and c["loss"] == 0 and c["diff_ppm"] == 20000
    x = t["motion_stages_transitions.csv"]
    assert sum(r["missing"] for r in x) == 20
    assert sum(r["n"] for r in x) == 1500
    with pytest.raises(ValueError):
        m.tables(rows[:-1])
