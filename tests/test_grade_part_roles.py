import pytest
from grade_part_roles import validate
from part_role_control import change


def test_cache():
    a = [0]
    b = [["gather", 0, 1.1]]
    entry = {"new": b, **change(a, b)}
    assert validate(a, entry, {"status": "ok"})["added"] == 1
    with pytest.raises(ValueError):
        validate(a, entry, None)
    with pytest.raises(ValueError):
        validate(a, None, {})
    with pytest.raises(ValueError):
        validate(b, {"new": b, **change(b, b)}, {})
    assert validate(b, {"new": b, **change(b, b)}, None)["changed"] == 0
