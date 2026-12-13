import pytest
from part_role_control import change, source


def test_control():
    a = ["gather", 0, 1.1]
    b = ["gather", 1, 1.1]
    assert change([0, a, a, a], [b, a, 0, b]) == {
        "changed": 3,
        "added": 1,
        "removed": 1,
        "reversed": 1,
    }
    with pytest.raises(ValueError):
        change([a], [])


def test_source():
    d = {"entries": {"sum": {"drawing": 2, "rules": {"program_fixed": [2]}}}}
    b = {"independent": {"drawing": 1}, "rules": {"program_fixed": [1]}}
    assert source(d, b, "sum") == (2, [2])
    assert source(d, b, "prefix") == (1, [1])
