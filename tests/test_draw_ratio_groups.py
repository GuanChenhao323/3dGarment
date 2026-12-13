import numpy as np
import pytest
from draw_ratio_groups import complete


def test_no_weak_bridge():
    x = np.array([[1, 0.95, 0.4], [0.95, 1, 0.9], [0.4, 0.9, 1]])
    assert complete(x) == [[0, 1], [2]]
    x[0, 2] = x[2, 0] = 0.5
    assert complete(x) == [[0, 1, 2]]
    x[0, 2] = 0.1
    with pytest.raises(ValueError):
        complete(x)


def test_isolated():
    assert complete(np.eye(3)) == [[0], [1], [2]]
    assert complete(np.empty((0, 0))) == []
