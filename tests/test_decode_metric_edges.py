import decode_metric_edges as m
import pytest


def test_denominator():
    d = {"rank": 1, "status": "limit"}
    row = m.decode(1, d, d)
    assert all(
        v["generation_rejected"] == 1 and not v["valid"] for v in m.summarize([row])
    )
    with pytest.raises(ValueError):
        m.decode(2, d, d)
    row["raw"]["valid"] = 1
    with pytest.raises(ValueError):
        m.summarize([row])


def test_impossible_panel():
    p = {
        "name": "x",
        "verts": [[0.0, 0.0], [20.0, 0.0], [20.0, 10.0], [0.0, 10.0]],
        "edges": [["line"]] * 4,
    }
    g = {
        "panels": [p],
        "stitches": [[["x", 0], ["x", 2], False], [["x", 1], ["x", 3], False]],
    }
    v, q = m.propose(g, [[100.0, 20.0], [10.0, 10.0]], None)
    assert q is None and v["polygon"] == v["unclosable"] == 1
