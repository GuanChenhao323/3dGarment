import itertools

import numpy as np
from program_capacity import LIMIT, feasible, options


def test_two_separately_correct_requests_can_be_incompatible():
    good = np.ones((2, 2), dtype=bool)
    split = np.eye(2, dtype=bool)
    s, idx = feasible([{"kind": good, "side": good, "three": split}])
    assert s["bundle_side"] == s["seam_three"] == 1
    assert not s["bundle_three"] and idx == [[]]
    s, idx = feasible([{"kind": good, "side": split, "three": split}])
    assert not s["bundle_side"] and s["seam_side"] == 1


def test_witness_order_and_truncation():
    g = [(9, [1, 0], [[1, 2], [2, 3]]), (3, [2], [[1], [3]])]
    out = list(options(g, [[0, 1], [0, 1]], 3, [[3, 2, 3]]))
    assert out[0] == ((1, 1), [3, 2, 3])
    assert {tuple(v) for _, v in out} == {(2, 1, 1), (2, 1, 3), (3, 2, 1), (3, 2, 3)}
    for n in (1, 3, 6, 8):
        choices = [(j, [j], [[0], [1]]) for j in range(n)]
        trials = list(options(choices, [[0, 1]] * n, n, [[1] * n]))
        assert trials[0][1] == [1] * n and len(trials) == min(2**n, LIMIT)
        if 2**n <= LIMIT:
            assert {tuple(t) for _, t in trials} == set(
                itertools.product([0, 1], repeat=n)
            )
