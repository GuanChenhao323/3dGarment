import pytest
import score_metric_edges as m


def test_reference_direction():
    a, b = ("panel", 0), ("other", 2)
    lengths = {a: 100.0, b: 150.0}
    assert m.bad(lengths, [["gather", b, a, 1.5]]) == []
    assert m.bad(lengths, [["gather", a, b, 1.5], ["seam_equal", a, b]]) == [0, 1]


def test_limit_and_zero_coverage(monkeypatch):
    monkeypatch.setattr(m, "interval", lambda x: [(0, 0, 0)] * x.shape[1])
    p = {"rank": 1, "status": "limit", "unseen": 1, "drawings": {}}
    for full in (True, False):
        row = m.assess(1, p, p, None, p, False, full)
        table, diffs = m.summarize([row], False, full)
        assert len(table) == 10 and len(diffs) == (144 if full else 96)
        assert all(
            x["n"] == 1 and not x["generated"] and not x["verified"] for x in table
        )
        row["program"]["verified"] = 1
        with pytest.raises(ValueError):
            m.summarize([row], False, full)


def test_only_discard_placement_for_topology():
    import numpy as np
    from anonymous_pattern import CLOSE, END, FREE, OPEN, draw

    tokens = [OPEN, FREE, CLOSE, END]
    x = np.zeros((4, 14))
    x[:3, :2] = [[0, 0], [50, 0], [0, 60]]
    g, _ = draw(tokens, [0, 0, 0, -1], x)
    g["panels"][0]["place"] = [0.1] * 6
    assert m.action_key(g) == tokens
    assert g["panels"][0]["place"] == [0.1] * 6
