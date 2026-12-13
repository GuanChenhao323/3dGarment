import numpy as np
from grade_gather_risk import PROBS, rank_law, release

from tests.test_free_boundary_lengths import sample


def test_tie_and_mixed_group():
    x = rank_law(
        [1, 1, 2, 2],
        np.array([1, 0, 0, 1]),
        np.array([[0.4, 1], [0.4, 0], [0.8, 0], [0.9, 1]]),
        200,
    )
    assert x[0, 0] == 0.625
    assert set(x[:, 0]) == {0.5, 0.625, 1}
    assert np.all(x[:, 1] == 1)


def test_threshold_releases_only_gather():
    p, t = sample()
    ops = [["gather", ("b", 0), ("a", 0), 1.3], t[1]]
    z = release(p, t, ops, [0, 1], {0: dict.fromkeys(PROBS, 0.5)}, {"protected": 0})
    assert z["none"]["feasible"] == 0
    assert z["conditional"]["released"] == 1 and z["conditional"]["feasible"] == 1
