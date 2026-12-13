import numpy as np
import pytest
from amount_intersection import overlap
from scipy.optimize import linprog


def test_gather_intersection():
    assert overlap((100, 150), (40, 160), [1.1])
    assert overlap((100, 150), (40, 160), [2])
    assert not overlap((100, 150), (40, 160), [1.1, 2])
    assert overlap((110, 110), (103, 103), [1.1])
    with pytest.raises(ValueError):
        overlap((100, 99), (10, 90), [1.1])


def test_random_lp():
    rng = np.random.default_rng(1212)
    for _ in range(120):
        d, r = np.sort(rng.uniform(1, 500, (2, 2)), axis=1)
        ratios = rng.uniform(1.1, 3, rng.integers(1, 4)).tolist()
        mat = np.array([[1 / x, -1] for x in ratios])
        lp = linprog(
            [0, 0],
            A_ub=np.vstack((mat, -mat)),
            b_ub=np.full(2 * len(ratios), 3.0),
            bounds=(d, r),
            method="highs",
        )
        assert lp.status in (0, 2)
        assert overlap(d, r, ratios) == lp.success
