import pytest

from experiments.structure import grade_assemble_late as s


def test_missing_role_case_and_control():
    old = (1, 1)
    goal = (2, 2)
    v = {"role": 1, "full": 0, "unsigned": 1}
    z = s.compare(old, goal, goal, v)
    assert z["recovered"] == z["graph_gain"] == 1
    with pytest.raises(ValueError):
        s.compare(goal, goal, goal, v)
    row = {"graph": 3, "base_graph": 3, "base_contour": 1, "contour": 1}
    assert s.gate(row, {"graph": 5, "base_graph": 3, "recovered": 2})
    assert not s.gate(row, {"graph": 5, "base_graph": 3, "recovered": 1})
