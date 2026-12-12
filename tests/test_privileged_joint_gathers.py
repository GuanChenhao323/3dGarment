import pytest
from privileged_joint_gathers import replace


def test_amount_requires_same_direction_and_declared_keeps_unmatched():
    a, b, c, d, e, f, g, h, i, j = [[name, 0] for name in "abcdefghij"]
    ops = [
        ["gather", a, b, 1.5],
        ["gather", c, d, 1.3],
        ["seam_equal", e, f],
        ["gather", h, g, 1.2],
        ["gather", i, j, 2.5],
    ]
    truth = [
        ["gather", a, b, 1.8],
        ["gather", d, c, 1.55],
        ["gather", e, f, 1.1],
        ["ease", g, h, 0.05],
    ]
    assert replace(ops, truth, "amount") == [truth[0], *ops[1:]]
    assert replace(ops, truth, "declared") == [*truth[:3], ["seam_equal", g, h], ops[4]]
    assert ops[0][-1] == 1.5 and ops[3][0] == "gather"
    with pytest.raises(ValueError):
        replace(ops, truth + truth, "amount")
    with pytest.raises(ValueError):
        replace(ops[1:], truth, "declared")
    with pytest.raises(ValueError):
        replace(ops, truth, "other")


def test_equal_unchanged():
    ops = [["seam_equal", ["x", 1], ["y", 1]]]
    for mode in ("amount", "declared"):
        assert replace(ops, ops, mode) == ops
        assert replace(ops, [], mode) == ops
