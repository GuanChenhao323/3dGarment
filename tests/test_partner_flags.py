import math

import numpy as np
from anonymous_pattern import CLOSE, OPEN
from partner_flags import agreement, attributes, choices


def test_threshold_and_ignored_closing():
    t = np.array([OPEN, OPEN + 1, CLOSE])
    assert attributes(t, [(2, 0.03), (3, math.log(1.1)), (4, math.log(2))]) == [1, 1, 0]
    assert attributes(t, [(0, 0), (4, math.log(1.2)), (1, 0.03)]) == [0, 0, 1]


def test_frequency_judges_exact_ties_and_missing_falls_back():
    a, b = (("a", "b"),), (("b", "c"),)
    v = [25, 0, 0]
    s = [0, 0, 0]
    flags = np.array([[0, 0, 0], [0, 0, 0], [1, 0, 0]])
    x = choices(a, {a: [0, 1], b: [2]}, flags, [2, 1, 0], v, s)["choices"]
    assert x["direct"] == x["shift"] == x["common"] == a
    assert x["flags"] == x["ease"] == b
    assert set(choices(a, {b: [2]}, flags, [2, 1, 0], v, s)["choices"].values()) == {a}
    assert agreement(v, [1, 0, 0], 2) == agreement(v, [3, 0, 0], 6)
