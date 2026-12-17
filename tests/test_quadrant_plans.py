import numpy as np
import pytest
from train_quadrant_plans import basis, transform


def test_shared_top_directions_and_fixed_sign():
    x = np.random.default_rng(6).standard_normal((18, 4, 9)).astype(np.float32)
    center, a, share = basis(x, 3)
    y = x.reshape(-1, 9) - center
    singular = np.linalg.svd(y, compute_uv=False)
    assert share == pytest.approx((singular[:3] ** 2).sum() / (singular**2).sum())
    assert np.all(a[np.abs(a).argmax(0), np.arange(3)] > 0)
    assert np.allclose(a.T @ a, np.eye(3), atol=1e-6)


def test_perturbing_one_quadrant_has_local_effect():
    x = np.ones((2, 4, 2), np.float32)
    state = {
        "mean": 0,
        "std": 1,
        "center": 0.5,
        "local": np.eye(2, dtype=np.float32),
        "principal": np.eye(2, dtype=np.float32),
    }
    x[1, 2, 0] = 10
    for k in ("local", "principal"):
        a, b = transform(x, state, k).numpy()
        assert np.flatnonzero(b - a).tolist() == [4]
        assert b[4] - a[4] == 4
