import numpy as np
import pytest
from measure_closure_motion import panel


def test_pose_and_scaling():
    x = np.array([[0.0, 0.0], [20.0, 0.0], [0.0, 10.0]])
    assert panel(x, x + [20, 30]) == pytest.approx((50, 0, 0))
    y = x @ np.array([[0.0, 1.0], [-1.0, 0.0]])
    raw, translated, rigid = panel(x, y + 10)
    assert raw >= translated > 0 and rigid == pytest.approx(0)
    assert panel(x, x * 2)[2] == pytest.approx(np.sqrt(500) / 2)


def test_minimax_translation():
    x = np.array([[0.0, 0.0], [20.0, 0.0], [0.0, 10.0]])
    diff = np.array([[-3.0, 0.0], [3.0, 0.0], [0.0, 4.0]])
    assert panel(x, x + diff + [11.0, 12.0])[1] == pytest.approx(3.5)
