import pytest
from project_agreed_values import transfer


def test_transfer_preserves_conflicting_roles_and_addresses():
    a, b = ["A", 0], ["B", 1]
    p = [
        ["gather", a, b, 1.5],
        ["ease", a, b, 0.1],
        ["gather", a, b, 1.3],
        ["gather", a, b, 1.2],
    ]
    e = [
        ["gather", b, a, 1.5],
        ["gather", a, b, 1.7],
        ["gather", a, b, 1.2],
        ["gather", a, b, 1.2],
    ]
    ops, agreed, changed = transfer(p, e)
    assert ops == p[:2] + e[2:]
    assert agreed == [2, 3] and changed == [2]
    assert p[2][3] == 1.3
    with pytest.raises(ValueError):
        transfer(p, e[:-1])
    with pytest.raises(ValueError):
        transfer([p[0]], [["gather", a, ["B", 2], 1.5]])
