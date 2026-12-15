from itertools import permutations

import numpy as np
import pytest
from assignment_envelope import TOL, assignments


def test_against_every_injection():
    rng = np.random.default_rng(5959)
    for m, n in [(1, 4), (2, 3), (3, 3), (3, 5), (4, 4)]:
        for _ in range(20):
            c = rng.integers(3, size=(m, n)) + rng.uniform(0, TOL, size=(m, n))
            scores = {
                tuple(enumerate(p)): sum(c[i, j] for i, j in enumerate(p))
                for p in permutations(range(n), m)
            }
            want = {k for k, x in scores.items() if x <= min(scores.values()) + TOL}
            assert set(assignments(c)) == want
            assert {
                tuple(sorted((j, i) for i, j in p)) for p in assignments(c.T)
            } == want


def test_excess_ties_stop():
    with pytest.raises(OverflowError):
        list(assignments(np.zeros((3, 3)), limit=5))
    with pytest.raises(ValueError):
        list(assignments([[np.nan]]))
    assert len(list(assignments([[0.0, TOL / 2]]))) == 2
    assert len(list(assignments([[0.0, TOL * 2]]))) == 1
