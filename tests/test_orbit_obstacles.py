import pytest
from orbit_obstacles import first, summarize, tables

Z = {
    "valid": 1,
    "complete": 1,
    "over": 0,
    "t1_fail": 0,
    "t2": 1,
    "verified": 0,
    "joint": 0,
    "full_rule": 0,
    "self_pass": 1,
}


def test_distinguish_overlaps():
    group = [
        dict(Z, over=1, t1_fail=1),
        dict(Z, t1_fail=1, t2=0),
        dict(Z, t2=0),
        Z,
        dict(Z, verified=1),
        dict(Z, verified=1, joint=1, full_rule=1),
    ]
    z = summarize(group)
    assert (
        z["residual"]
        == z["cut"]
        == z["t2"]
        == z["rematch"]
        == z["joint"]
        == z["verified_only"]
        == 1
    )
    assert z["over_own_pass"] == 1 and z["any_cut"] == 2 and z["incomplete_rule"] == 5
    with pytest.raises(ValueError):
        first(dict(Z, over=1, verified=1))


def test_exclusive_groups():
    row = {"adaptive": Z, "free": Z, "flat": Z, "graph": dict(Z, complete=0)}
    counts = tables([row])
    assert [r["n"] for r in counts] == [1, 0, 0, 0] + [0, 1, 0, 1] * 2
