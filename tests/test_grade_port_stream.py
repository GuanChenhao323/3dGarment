import pytest
from grade_port_stream import ALL, RULES, check, evaluate, summarize


def test_failures():
    entry = {
        "drawing": {"status": "limit"},
        "solutions": {k: {"status": "generation_rejected"} for k in RULES},
    }
    r, _ = evaluate(None, None, (None, None), entry, 0)
    assert not r["raw"]["valid"]
    rows = [{"rank": 1, "unseen": 1, **dict.fromkeys(ALL, r)}]
    raw, table, tests = summarize(rows)
    assert all(t["n"] == 1 and t["valid"] == 0 for t in raw)
    assert all(
        t["generation_rejected"] == 1 and t["verified"] == 0 and t["iou_ppm"] == 0
        for t in table
    )
    assert all(t["tied"] == 1 for t in tests)
    with pytest.raises(ValueError):
        check({**r["program"], "verified": 1}, r["raw"], 0)


def test_no_solve_for_rejected():
    with pytest.raises(ValueError, match="without drawing"):
        evaluate(
            None,
            None,
            (None, None),
            {
                "drawing": {"status": "generation_rejected"},
                "solutions": {k: {"status": "ok"} for k in RULES},
            },
            0,
        )
