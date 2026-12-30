import numpy as np
import pytest

from experiments.structure.readback_gather_edit import upper


def test_straight_and_scaled():
    d = np.array([100, 0])
    assert upper(d, 100, 10) == pytest.approx(20)
    assert upper(d, 150, 10) == pytest.approx(30)
    assert upper(-d, 100, 0) == 0


def test_oblique_envelope():
    d = np.array([-60, 80])
    bound = upper(d, 125, 10)
    assert bound == pytest.approx(1.25 * np.hypot(60, 100) - 125)
    for x in range(-20, 21):
        for y in range(-20 + abs(x), 21 - abs(x)):
            assert 1.25 * np.linalg.norm(d + [x, y]) - 125 <= bound + 1e-8
