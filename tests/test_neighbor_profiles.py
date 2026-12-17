import numpy as np
import pytest
from plan_neighbors import empirical
from profile_energy import penalty, tails


def test_risk_is_average_distance_to_neighbors():
    y = np.array(
        [[0, 2], [2, 0], [1, 1], [3, 0], [3, 1], [1, 0], [0, 0], [1, 2], [0, 2]]
    )
    train = np.stack([np.r_[a >= np.arange(1, 4), b >= np.arange(1, 3)] for a, b in y])
    p = tails(empirical(train, list(range(8))), [3, 2])
    counts = [4, 1]
    assert penalty(counts, p) == np.abs(counts - y[:8]).sum(1).mean()
    with pytest.raises(ValueError):
        empirical(train, [0] * 8)
