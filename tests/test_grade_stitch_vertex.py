import pytest

pytest.importorskip("torch")
from grade_stitch_vertex import BASE, DRAW, RULES, as_trace, summarize


def test_no_selective_denominator_for_verification():
    values = {**dict.fromkeys(BASE, 0), "solver_failed": 1}
    row = {"rank": 1, "unseen": 1, **{m: {r: values for r in RULES} for m in DRAW}}
    table, contrasts = summarize([row], False)
    assert len(table) == 24
    assert all(t["n"] == t["solver_failed"] == 1 and not t["verified"] for t in table)
    assert all(v["tied"] == 1 for v in contrasts)
    values["valid"] = 1
    with pytest.raises(ValueError):
        summarize([row], False)


def test_use_drawing_specific_bad_set():
    t = as_trace({"ops": [1, 2], "bad": [0], "fixed_bad": [1], "correspondence": []})
    assert t == {"oracle": [1, 2], "before": [0], "correspondence": []}
