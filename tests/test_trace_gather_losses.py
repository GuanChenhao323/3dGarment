import pytest
from guard_cut_geometry import failures
from trace_gather_losses import attribution, diagnose

from tests.test_free_boundary_lengths import sample


def test_signed_contributions():
    assert attribution(120, 56, 2, 2)["cause"] == "projection"
    assert attribution(120, 55, 2, 120 / 57.5)["cause"] == "addition"
    assert attribution(120, 55, 2, 120 / 55)["cause"] == "amount"
    assert attribution(120, 50, 2, 120 / 55)["cause"] == "both"
    with pytest.raises(ValueError):
        attribution(120, 59, 2, 120 / 55)


def test_nested_constraints():
    p, _ = sample()
    t = ["gather", ("b", 0), ("a", 0), 1.3]
    x = ["gather", ("b", 0), ("a", 0), 2.0]
    blocked = ["gather", ("b", 0), ("a", 0), 3.0]

    def check(*args):
        return diagnose(p, failures(p), *args)["block"]

    assert check(blocked, blocked, [], []) == "rotation_bound"
    assert check(t, x, [], []) == "pair"
    assert check(t, t, [x], []) == "predicted"
    assert check(t, t, [], [x]) == "retained"
    assert check(t, t, [], []) == "witness"
