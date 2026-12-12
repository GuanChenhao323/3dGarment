import numpy as np
import pytest

pytest.importorskip("torch")
import predict_gather_distribution as p


def test_windows_and_median():
    prob = np.array([0.45, 0.22, 0.33])
    ratios = np.array([1.1, 1.4, 1.5])
    assert p.decisions(prob, ratios, 500) == (1, 0)
    assert p.decisions(prob, ratios, 0) == (1, 1)
    assert p.decisions(prob, ratios, 40) == (1, 1)
    with pytest.raises(ValueError):
        p.decisions(prob * 2, ratios, 60)
    with pytest.raises(ValueError):
        p.decisions(prob, ratios, -1)


def test_asymmetric_window():
    # 1.1/1.2 fits at 35 mm but the reverse fails.
    assert p.decisions(np.array([0.4, 0.6]), np.array([1.1, 1.2]), 35) == (1, 0)
    d = {"status": "limit", "rank": 1}
    assert not p.solve(1, None, None, None, d, None, d)["paths"]
    with pytest.raises(ValueError):
        p.solve(2, None, None, None, d, None, d)
