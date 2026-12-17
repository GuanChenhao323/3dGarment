import numpy as np
import pytest
from window_draw import GRID, E, pick, policies


def test_window_depends_on_receiver_scale():
    p = np.zeros(E)
    p[[1, 10, 11]] = [0.4, 0.3, 0.3]
    assert pick(p, 100, 10)[1] == pytest.approx(1)
    assert pick(p, 300, 10)[1] == pytest.approx(0.6)
    assert pick(p, 300, 10, True)[0] == GRID[1]
    with pytest.raises(ValueError):
        pick(p, 0, 10)


def test_joint_choice_and_gather_protection():
    hist = np.full((2, E), 1 / E)
    code = ["ease", 0, GRID[E // 2]]
    p = [0.35, 0.6, 0.05, 0, 0]
    assert policies(code, p, hist, [20, 500])[-1] == 0
    assert policies(code, p, hist, [500, 20])[-1] == code
    g = ["gather", 1, 1.7]
    assert policies(g, [0, 0, 0, 0, 1], hist, [500, 20]) == [g] * 5
