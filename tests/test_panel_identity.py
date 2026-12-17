import numpy as np
import pytest
from panel_identity import decisions, descriptor, risk


def test_direction_and_origin():
    p = np.array([[0.0, 0], [30, 0], [25, 6], [0, 60]])
    a = descriptor(p)
    np.testing.assert_allclose(a, descriptor(p + 30), atol=1e-11)
    np.testing.assert_allclose(a, descriptor(p[[0, 3, 2, 1]]), atol=1e-11)
    assert np.linalg.norm(a - descriptor(p[:, ::-1])) > 1


def test_relative_guard_cancels_common_deformation_and_uses_floor():
    a = np.array([[0.0, 0], [10, 0]])
    assert risk(a, a + 100)["relative"] == 0
    assert risk(a, a * 0.5)["alarm"] == 1
    assert risk(a, a * 0.501)["alarm"] == 0
    assert risk(a, a[::-1])["relative"] == 2
    assert risk(a[:1], a[:1] + 1)["relative"] == 0
    assert risk(a * 0, a * 0.3)["relative"] == 0.5
    with pytest.raises(ValueError):
        risk(a, a[:1])


def test_matched_budget_and_tie_break():
    rows = [
        {"rank": i, "count": 2, "motion": i, "alarm": int(i % 2 == 0)}
        for i in range(10)
    ]
    d = decisions(rows)
    assert d == decisions(rows[::-1])
    assert d["relative"] == {0, 2, 4, 6, 8}
    assert len(d["count"]) == 5 and d["motion"] == set(range(5, 10))
    with pytest.raises(ValueError):
        decisions(rows * 2)
