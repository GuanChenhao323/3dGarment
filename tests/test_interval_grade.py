import numpy as np
from compare_visible_repairs import pair
from grade_interval_neighbors import grade, moves


def test_wrong_donor_and_distance_separated():
    a, b = ("left", 0), ("right", 0)
    data = ({"left": 1, "right": 1}, [(a, b, 0)])
    truth = {pair(a, b): ("gather", a, 1.5, 300.0)}
    results = [
        grade(data, [op], truth, None, False)
        for op in (0, ["gather", 1, 1.5], ["gather", 0, 1.52], ["gather", 0, 1.509])
    ]
    assert [r["side"] for r in results] == [0, 0, 1, 1]
    assert [r["full_rule"] for r in results] == [0, 0, 0, 1]


def test_net_movement_conserves_complete_count():
    x = np.array([0, 1, 1, 2, 3, 3, 4, 4, 4])
    y = np.array([0, 4, 2, 4, 4, 4, 1, 3, 4])
    s = moves(x, y)
    assert s["gain_amount"] == 2 and s["lose_kind"] == 1
    assert sum(v if k.startswith("gain") else -v for k, v in s.items()) == sum(
        y == 4
    ) - sum(x == 4)
