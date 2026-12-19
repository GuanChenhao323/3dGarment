import math

from audit_tie_capacity import limits, peak
from tied_bundles import ranges


def test_closed_overlap_and_range():
    assert peak([(1, 2), (2, 3), (5, 6)], 1, 4) == (2, 2)
    assert peak([(1, 2), (3, 4)], 2.5, 2.8)[0] == 0
    assert peak([(1, 2), (1, 4), (1, 3)], 1.6, 4) == (3, 1.8)


def example(rows):
    m = {"bank": [[([0], [0], 0), ([5], [math.log(1.4)], 0)]] * 2}
    opts = {
        (h, j): [(5, ["gather", 0, 1.4], 1.2, 1.8) if j else (0, 0, 1.0, 1.0)]
        for h in range(2)
        for j in range(2)
    }
    g = {
        "members": [0, 1],
        "states": [[0, 0], [1, 1]],
        "choices": {"tied": [[1, 1.4], [1, 1.4]]},
    }
    return limits(g, rows, rows[:1], ranges(opts, m), opts, m)


def test_conflict_and_retention():
    r = example(
        [(0, 0, ("gather", True, 1.25, 125)), (1, 0, ("gather", True, 1.6, 160))]
    )
    assert r == {
        "free": 2,
        "mask": 2,
        "state": 2,
        "shared": 1,
        "scalar": 1,
        "retain": 1,
    }


def test_missing_and_direction():
    r = example([(0, 0, ("gather", False, 1.25, 125))])
    assert not any(r.values())
    r = example([(1, 0, ("seam_equal", True, None, 200))])
    assert r["scalar"] == 0 and r["retain"] == r["shared"] == 1
