import pytest

from experiments.structure.declared_projection import outcome, split


def test_partition():
    assert [split(*x) for x in ((0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1))] == [
        "incomplete",
        "role",
        "amount",
        "correct",
    ]
    with pytest.raises(ValueError):
        split(1, 0, 1)


def test_fail_order():
    x = {"valid": 1, "joint": 0, "over": 1, "t1_fail": 1, "stable_cut": 0}
    assert outcome(x, None) == outcome(x, 10.1) == "outside"
    assert outcome(x, 10.000001) == "residual"
    x.update(over=0)
    assert outcome(x, 10) == "cut"
    x.update(t1_fail=0)
    assert outcome(x, 10) == "rematch"
    x.update(stable_cut=1)
    assert outcome(x, 10) == "t2_only"
    assert outcome({"valid": 0, "joint": 0}, None) == "rejected"
