import pytest

from experiments.structure.grade_material_slots import possible, restricted
from experiments.structure.predict_material_slots import validate


def test_roles_and_assignment_separated():
    a = ["gather", 1, 1.2]
    b = ["gather", 1, 1.7]
    e = ["ease", 1, 0.02]
    offers = {"ordinal": [a, 0], "port_whole": [b, e]}
    assert restricted(offers, [b, 0]) == {"ordinal": [a, 0], "port_whole": [b, 0]}
    with pytest.raises(ValueError):
        restricted(offers, [["gather", 0, 1.35], 0])
    problem = (
        1,
        {(0, 0): {3}},
        [("gather", True, 1.5, 200), ("ease", False, 0.04, 300)],
    )
    assert not possible(problem, [["gather", 1.5]])
    assert possible(problem, [["gather", 1.5], ["ease", 0.04]])
    assert not possible(problem, [["gather", 1.5], ["ease", 0.06]])
    assert not possible(None, [["gather", 1.5]])


def test_reject_unoffered_side():
    op = ["gather", 1, 1.2]
    old = {"ops": [op], "slots": [], "binding": [-1]}
    bad = {"ops": [["gather", 0, 1.5]], "slots": [["gather", 1.5]], "binding": [0]}
    with pytest.raises(ValueError, match="Illegal assignment"):
        validate([[op, op]], {"ordinal": old, "port": old, "adaptive": bad})
