import pytest
from grade_motion_limits import retain

GOOD = {"verified": 1, "joint": 1}
OK = {"structural": 1, "bad": [], "own_bad": []}


def test_target_and_reader_are_distinct():
    proof = {"dxf": OK, "mesh": {**OK, "own_bad": [1]}}
    z = retain(GOOD, proof)
    assert z["retained"] == 1 and z["retained_joint"] == 0
    z = retain(GOOD, {"dxf": OK, "mesh": {**OK, "bad": [1]}})
    assert z["retained"] == z["retained_joint"] == 0
    z = retain(GOOD, {"dxf": OK, "mesh": OK})
    assert z["retained"] == z["retained_joint"] == 1


def test_conversion_failures():
    with pytest.raises(ValueError):
        retain(GOOD, {"dxf": OK})
    z = retain(GOOD, {"dxf": OK, "mesh": {"structural": 0, "exception": "ValueError"}})
    assert z["retained"] == 0 and z["mesh_error"] == 1
    assert retain({"verified": 0, "joint": 0}, {})["retained"] == 0
