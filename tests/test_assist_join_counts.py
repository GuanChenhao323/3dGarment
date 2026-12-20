import numpy as np

from experiments.structure.assist_join_counts import Assisted, compare
from tests.test_decode_join_counts import tiny


def test_separate_count_and_address():
    base = tiny()
    p = Assisted(base.a, base.c, base.domain)
    target = ({"p": 3, "q": 3}, [(("p", 0), ("q", 0), 0)])
    x = np.zeros((6, 3))
    links = np.array([2.0, 5.0, 1.0, 9.0])
    bonus = np.zeros(3)
    for step, ids in enumerate(([0, 3], [0, 1], [1], [1], [0], [0])):
        p.restrict(target, step)
        assert p.solve(x, links, bonus, {})["ids"] == ids
    invalid = ({"p": 3, "q": 3}, [(("p", 0), ("q", 0), 1)])
    assert compare(target)[:-1] == compare(invalid)[:-1]
    p.restrict(invalid, 5)
    assert p.solve(x, links, bonus, {}) == {"failure": "infeasible"}
