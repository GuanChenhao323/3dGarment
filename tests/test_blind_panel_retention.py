import numpy as np
import pytest

from experiments.structure.blind_panel_retention import decide


def test_bijection_and_nearest_are_distinct():
    x = decide(np.array([[2.0, 1.0], [8.0, 0.0]]), True)
    assert (x["assignment"], x["nearest"], x["own"]) == (0, 1, 0)
    y = decide(np.array([[3.0, 1.0], [0.0, 2.0]]), False)
    assert y["assignment"] == y["nearest"] == y["own"] == 1 and y["margin"] == 4


def test_ties_and_missing_panels():
    for c in (np.ones((2, 2)), np.diag([1e-8, 1e-8]), np.zeros((1, 1))):
        x = decide(c, False)
        assert not (x["assignment"] or x["nearest"])
    for c in (np.array([[np.nan]]), np.ones((3, 2))):
        with pytest.raises(ValueError):
            decide(c, True)
