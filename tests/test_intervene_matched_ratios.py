import pytest
from intervene_matched_ratios import replace


def test_direction_and_unmatched():
    s = [[["a", i], ["b", i]] for i in range(5)]
    base = [
        ["gather", 0, 1.1],
        ["gather", 0, 1.2],
        0,
        ["gather", 1, 1.1],
        ["gather", 1, 2.0],
    ]
    ops = [
        ["gather", *s[0], 1.4],
        ["gather", *reversed(s[1]), 1.5],
        ["gather", *s[2], 1.6],
        ["ease", *s[3], 0.05],
    ]
    p, c = replace(s, base, ops)
    assert p["solver"] == p["amount"] == [["gather", 0, 1.4], *base[1:]]
    assert p["roles"] == [
        ["gather", 0, 1.4],
        ["gather", 1, 1.5],
        ["gather", 0, 1.6],
        0,
        base[4],
    ]
    assert c == {
        "matched": 4,
        "gathers": 3,
        "eligible": 1,
        "missing": 1,
        "reversed": 1,
        "false": 1,
        "changed": 1,
    }
    assert p["late"] == base and base[0][2] == 1.1
    with pytest.raises(ValueError):
        replace(s, base, ops + ops[:1])


def test_no_match():
    p, c = replace([], [], [])
    assert not any(c.values()) and not any(p.values())
