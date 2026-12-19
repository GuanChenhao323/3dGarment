import numpy as np
import pytest
from agreed_rematching import penalty


def test_constrained_assignment_competition():
    c = np.array([[1.0, 2.0], [2.0, 9.0], [15.0, 15.0]])
    assert penalty(c, [(0, 0)]) == 6
    assert penalty(c, [(0, 1), (1, 0)]) == 0
    assert penalty(c.T, [(0, 0), (1, 1)]) == 6
    assert penalty(np.ones((3, 2)), [(2, 1)]) == 0
    with pytest.raises(ValueError):
        penalty(c, [(0, 0), (1, 0)])
