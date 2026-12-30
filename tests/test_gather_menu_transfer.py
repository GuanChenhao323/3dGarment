import math

import pytest
from compare_visible_repairs import pair

from experiments.structure.gather_menu_transfer import choose, proposals


def test_near_and_center():
    assert choose([0, 1, 2], [3, 2, 1]) == (0, 0)
    assert choose([0, 1, 2], [3.1, 3, 1]) == (1, 2)
    assert choose([0, -1, 1], [4, 2, 2]) == (1, 1)
    assert choose([0, 2], [4, 4]) is None
    with pytest.raises(ValueError):
        choose([], [])


def test_joint_gathers():
    a, b, c, d = [("p", i) for i in range(4)]
    links = [
        {"source": "gt_match", "stitch": i, "gt": [u, v]}
        for i, (u, v) in enumerate([(a, b), (c, d)])
    ]
    codes = [["gather", 0, 1.2], ["gather", 1, 1.2]]
    groups = ([(0, 0, 0), (0, 0, 1)], [(0, 0)])
    grids = {(0, 0): ({0, 1}, list(map(math.log, [1.2, 1.5, 1.52, 1.9])))}
    bank = [[([5, 6], [], None)]]
    truth = {pair(a, b): ("gather", a, 1.52, 150), pair(c, d): ("gather", d, 1.52, 180)}

    def call():
        return proposals(codes, groups, grids, bank, truth, links)

    assert call() == ("change", {"near": [1], "center": [2]})
    truth[pair(c, d)] = ("gather", d, 1.9, 180)
    assert call() == ("empty", None)
    truth[pair(c, d)] = ("gather", c, 1.52, 180)
    assert call() == ("frozen", None)
    links[1]["source"] = "unmatched"
    assert call() == ("incomplete", None)
