import pytest
from check_interface_closure import join, table


def test_crossing_flags():
    x = ((0, 1, 0), (1, 0, 1))
    y = ((7, 8, 1), (8, 7, 0))
    assert join(("left_ftorso", "skirt_front"), x, y) == ((0, 7, 0), (1, 8, 1))
    assert join(("ins_skirt_front_0", "left_ftorso"), x, y) == ((7, 0, 1), (8, 1, 0))
    with pytest.raises(ValueError):
        join(("left_ftorso", "skirt_front"), x, ((2, 0, 0), (5, 1, 0)))
    with pytest.raises(ValueError):
        join(("left_ftorso", "right_ftorso"), x, y)


def test_nested_counts():
    rows = [
        {"novel": i < 42, "level": min(i, 4), "hit": int(i == 1)} for i in range(500)
    ]
    t = table(rows)
    assert [r["reachable"] for r in t] == [1, 2, 3, 4]
    assert [r["vertical_hits"] for r in t] == [0, 1, 1, 1]
    with pytest.raises(ValueError):
        table(rows[1:])
