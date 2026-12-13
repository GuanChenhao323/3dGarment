import pytest
from audit_hit_caps import feasible, limits

from tests.test_free_boundary_lengths import sample


def test_crossed_caps():
    ops = ["a", "b", "c"]

    def rule(k):
        return limits(ops, [0.8, 3, 7], ["target"], k)

    assert rule("none") == (["target", "a", "b"], [2.99] * 3)
    assert rule("hit")[1] == [2.99, 0.8, 2.99]
    assert rule("miss")[1] == [2.99, 2.99, 2.99, 7]
    assert rule("both")[1] == [2.99, 0.8, 2.99, 7]
    with pytest.raises(ValueError):
        rule("other")


def test_infeasible_is_distinct_from_failure():
    p, _ = sample()
    assert feasible(p, [["gather", ("b", 0), ("a", 0), 3.0]], [2.99]) is None
