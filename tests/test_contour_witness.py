from collections import Counter

import numpy as np
from contour_witness import compare, permute, predict, score


def test_multiplicity_loops_and_missing_panels():
    x = np.array([[0.0], [1.0], [2.0]])
    a = (x, Counter({(0, 0): 2, (0, 1): 2, (1, 2): 1}))
    b = (x[[1, 0]], Counter({(1, 1): 1, (0, 1): 3}))
    assert score(a, b) == (3, 0)
    assert score(a, None) == (0, 0)
    assert score(a, a) == (5, 0)


def test_shift_by_predicted_count_only():
    a = (np.zeros((3, 1)), {})
    b = (np.zeros((2, 1)), {})
    assert permute([a, b, None, a, a]) == [3, None, None, 4, 0]


def test_two_opposite_votes_and_tie():
    g = Counter({(0, 0): 1})
    a = (np.array([[0.0], [4.0]]), g)
    b = (a[0][::-1], g)
    assert compare([a, b], a) == {"votes": 1, "distance": 0.0}
    v = predict({"a": [a], "b": [b]}, {"a": [None], "b": [None]}, 0, [a, b])
    assert v["margins"] == {"a": 1, "b": -1, "both": 0, "wrong": 0, "distance": 0.0}
