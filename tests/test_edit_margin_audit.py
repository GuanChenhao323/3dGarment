from copy import deepcopy

import pytest

from experiments.structure import audit_edit_margin as a


def sample():
    return {
        "slots": ["a", "b"],
        "actions": [
            a.OPEN + 3,
            a.OPEN,
            a.FREE,
            a.NEXT,
            a.CLOSE + 1,
            a.CLOSE,
            a.FREE,
            a.END,
        ],
        "stitches": [[["p000", 1], ["p001", 1], 0], [["p001", 0], ["p000", 0], 1]],
        "mode": [0, 0],
        "operations": [["gather", 1, 1.3], 0],
        "changes": 0,
        "fine": 0.0,
    }


def test_directed_parallel_joins_and_invalid_operand():
    p = sample()
    g = a.graph(p)
    assert g == {("a",): 1, ("b",): 1, ("a", "b"): 2}
    p["operations"][0][1] = 2
    with pytest.raises(ValueError, match="instruction"):
        a.graph(p)
    p = sample()
    p["stitches"][0][2] = 1
    with pytest.raises(ValueError, match="addresses"):
        a.graph(p)
    p = sample()
    p["stitches"].reverse()
    with pytest.raises(ValueError, match="addresses"):
        a.graph(p)
    assert a.deltas(g, {**g, ("c",): 1}) == (1, "presence")
    assert a.deltas(g, {**g, ("a", "b"): 1, ("a", "a"): 1}) == (2, "fixed")
    assert a.deltas(g, {**g, ("a", "b"): 1}) == (1, "changed")


def test_two_lists_have_to_defeat_each_others_competitors():
    p = sample()
    q = deepcopy(p)
    q.update(slots=["a", "c"], changes=4, fine=3.0)
    b = deepcopy(p)
    b["actions"][-1:] = [a.NEXT, a.FREE, a.FREE, a.FREE, a.END]
    b.update(slots=["a", "b", "c"], changes=1, fine=1.0)
    arms = {"sum": {"entries": [p, b]}, "margin": {"entries": [p, q]}}
    assert a.validate(arms) == {
        "sum": ["anchor", "presence"],
        "margin": ["anchor", "fixed"],
    }
    q["fine"] = 5.0
    with pytest.raises(ValueError, match="Cheaper"):
        a.validate(arms)
