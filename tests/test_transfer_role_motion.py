"""Exercise the edit and conversion accounting independently of the study data."""

import pytest
from transfer_role_motion import gather, increase, indicators


def test_gather_selection():
    a, b = ("a", 1), ("b", 2)
    original = [["ease", a, b, 0.12], ["gather", b, a, 1.25]]
    assert gather(original) == 1
    assert gather(original[:1]) is None
    raised = increase(original, 1)
    assert raised[0] == original[0]
    assert raised[1][:3] == original[1][:3]
    assert raised[1][3] == pytest.approx(1.3125)
    assert original[1][3] == 1.25
    with pytest.raises(ValueError):
        increase(original, 0)


def test_edited_join_is_not_whole_drawing():
    clean = {"structural": 1, "bad": [], "own_bad": []}
    z = {k: clean for k in ("analytic", "dxf", "mesh")}
    assert indicators(z, 0)["retained"] == 1
    z["mesh"] = {**clean, "own_bad": [1]}
    j = indicators(z, 0)
    assert j["target_retained"] == 1 and j["retained"] == 0
    assert j["mesh_own_bad_new"] == 1
    z["dxf"] = {"structural": 0, "exception": "ValueError"}
    assert not indicators(z, 0)["target_retained"]
    assert not indicators({}, None)["retained"]
