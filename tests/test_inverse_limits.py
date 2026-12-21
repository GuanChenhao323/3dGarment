import pytest

from experiments.structure.inverse_limits import classify


def test_separate_obstructions_from_downstream_failures():
    x = {"verified": 0, "over": 3, "t1_fail": 0}
    assert classify("free", x) == "free"
    assert classify("screen", x) == "residual"
    x["over"] = 0
    assert classify("screen", x) == "other"
    x["t1_fail"] = 1
    assert classify("screen", x) == "cut"
    with pytest.raises(ValueError):
        classify("closure", x)
