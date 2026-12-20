import pytest
from audit_ordered_instructions import annotated, rings

from experiments.structure.order_command_distance import exact


def example(marks):
    data = ({k: 2 for k in "abcd"}, [(("a", 0), ("b", 0), 0), (("c", 1), ("d", 1), 0)])
    return rings(annotated(data, ops=marks), True)


def test_no_reusing_a_correct_component_twice():
    t = example([0, 0])
    a = example([0, ("ease", 0, 0.05)])
    b = example([("gather", 0, 1.5), 0])
    out = exact(a, b, t)
    assert out["named"]["kind"]["cost"] == out["ordinal"]["kind"]["cost"] == 1
    assert out["switch"]["full"]["cost"] == 0
    assert len({y for x, y in out["switch"]["full"]["map"]}) == 4


def test_complete_command_not_mixed_fields():
    data = ({"a": 3, "b": 1}, [(("a", 0), ("b", 0), 0), (("a", 1), ("a", 2), 1)])

    def parts(t):
        return rings(annotated(data, ops=[t, 0]), True)

    a = parts(("gather", 0, 1.7))
    b = parts(("gather", 1, 1.3))
    truth = {
        tuple(sorted((x, y))): (
            "gather" if j == 0 else "seam_equal",
            x,
            1.3 if j == 0 else None,
            100.0,
        )
        for j, (x, y, f) in enumerate(data[1])
    }
    z = exact(a, b, rings(annotated(data, truth=truth), True))
    assert z["switch"]["direction"]["cost"] == 0
    assert z["switch"]["full"]["cost"] == 1
    with pytest.raises(ValueError):
        exact(a, example([0, 0]), a)
