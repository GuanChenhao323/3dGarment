import pytest

from experiments.structure import height_motion as m


def test_budget():
    assert [m.band(x) for x in (10.000001, 10.0001, 18, 30, 31, None)] == list(m.BANDS)
    with pytest.raises(ValueError):
        m.band(float("nan"))


def test_partition():
    z = {"over": 0, "t1_fail": 1, "stable_cut": 0, "joint": 0}
    assert m.outcome("screen", z) == "cut"
    with pytest.raises(ValueError):
        m.outcome("fixed", z)
    z["over"] = 1
    assert m.outcome("screen", z) == "residual"
    assert m.outcome("fixed", z) == "fixed"


def test_gate():
    t = {
        "n": 500,
        "incomplete": 311,
        "pass": 104,
        "free": 42,
        "fixed": 10,
        "closure": 6,
        "coupled": 7,
    }
    assert m.gate(t)["focus"] == "degrees"
    t["free"] = 43
    assert m.gate(t)["focus"] == "coordinates"
