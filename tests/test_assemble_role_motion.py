"""The selection must not depend on downstream success."""

from assemble_role_motion import select


def test_first_available_difference_even_on_failure():
    rows = [
        {"rank": 9, "distinct": 1, "verified": 1},
        {"rank": 4, "distinct": 1, "verified": 0},
        {"rank": 2, "distinct": 0, "verified": 1},
    ]
    assert select(rows) == (4, 2)
    assert select(rows[-1:]) == (None, 0)
