import numpy as np
import pytest
from decode_joint_commands import adjustments, penalties, trade


def test_pool():
    raw = np.array([[9.0, -1000.0, -1000.0, 4.0, 3.0, 2.0]])
    group = [0, 1, 1, 2, 2, 2]
    pooled = np.logaddexp.reduceat(raw, [0, 1, 3], axis=1)
    delta = adjustments(raw, pooled, group)
    assert delta[0, 0] == 0 and np.all(delta <= 0)
    assert delta[0, 1] == pytest.approx(-np.log(2))
    np.testing.assert_allclose(pooled + delta, [[9, -1000, 4]])
    with pytest.raises(ValueError):
        adjustments(raw, pooled, [0, 1, 2, 1, 2, 2])
    with pytest.raises(ValueError):
        adjustments(raw, pooled + 1, group)


def test_shift():
    d = np.arange(500)
    assert penalties(d, 251, True) == {"joint": 250, "shift": 0}
    assert penalties(d, 500, True) == {"joint": 499, "shift": 249}
    assert penalties(d, 1, False) == {"joint": 0}


def test_objective_trade():
    class Decoder:
        offsets = np.array([0, 2])

    a = {"actions": [], "picks": [0]}
    b = {"actions": [], "picks": [1]}
    assert trade(Decoder, a, b, [1.0, 0.9], np.array([-0.3, 0.0])) == [0.1, 0.3]
    with pytest.raises(ValueError):
        trade(Decoder, a, b, [1.0, 0.5], np.array([-0.3, 0.0]))
    assert trade(Decoder, a, {}, None, None) is None
