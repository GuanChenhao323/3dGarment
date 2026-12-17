from itertools import product

import numpy as np
import pytest
from marginal_draw import Search, marginals, median, probabilities


def test_independent_slots_and_absence():
    p = np.array([[0.25, 0.5], [0, 0.3], [0.5, 0.1]])
    pmf = marginals(p)
    truth = np.zeros_like(pmf)
    for v in product((0, 1, 2), repeat=3):
        prob = np.prod([p[i, k] if k < 2 else 1 - p[i].sum() for i, k in enumerate(v)])
        for d in range(2):
            truth[d, v.count(d)] += prob
    assert np.allclose(pmf, truth)
    assert median(marginals(np.array([[0.5, 0.5]]))).tolist() == [0, 0]
    with pytest.raises(ValueError):
        marginals(np.array([[0.7, 0.5]]))


def test_present_isolated_panel_has_a_zero_degree():
    s = Search(
        [("a",), ("a", "a")],
        [[(), (0, 0, 0), (1, 1, 0), (0, 1, 1)], [(), ((0, 1, 0),)]],
    )
    p = probabilities(s, np.zeros(6), 3)
    assert np.allclose(p, [[0.25, 0, 0.5]])
