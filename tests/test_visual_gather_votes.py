import numpy as np
import pytest
from compare_visible_repairs import pair
from visual_gather_votes import ARMS, choices, substitute, weights

from sewable.gen.stitch_program import compact


@pytest.mark.parametrize("n,d", [(15, 5), (7, 20)])
def test_hit_regression_and_training_rotation(n, d):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(n, d))
    y = rng.integers(0, 2, n)
    q = rng.normal(size=(3, d))
    a = weights(x, q)
    assert np.allclose(a.sum(0), 1)
    for shift in (0, n // 2):
        design = np.c_[np.ones(n), np.roll(x, shift, axis=0)]
        reg = np.diag([0] + [1] * d)
        direct = np.linalg.solve(design.T @ design + reg, design.T @ y)
        assert np.allclose(y @ np.roll(a, shift, axis=0), np.c_[np.ones(3), q] @ direct)


def test_interval_sweep_matches_enumeration():
    rng = np.random.default_rng(12)
    v = np.array([1.1, 1.1, 1.17, 1.21, 1.23, 1.9, 2.4])
    w = rng.normal(size=(len(v), 3))
    raw = 1.36
    for length in (10, 100, 175, 340):
        lo = np.maximum(1.1, v - 3 * v / length)
        hi = v + 3 * v / length
        edges = np.unique(np.r_[lo, hi])
        candidates = np.unique(np.r_[v, raw, edges, (edges[:-1] + edges[1:]) / 2])
        fit = ((candidates[:, None] >= lo) & (candidates[:, None] <= hi)) @ w
        out = choices(v, w, length, raw)
        for k, s in zip(ARMS, fit.T, strict=True):
            good = candidates[s >= s.max() - 1e-10]
            assert out[k] == min(good, key=lambda x: (abs(x - raw), x))
    assert choices(v, w, 0, raw) == dict.fromkeys(ARMS, raw)
    assert choices(v, 0 * w, 100, raw) == dict.fromkeys(ARMS, raw)


def test_gather_only():
    a, b = ["back", 0], ["front", 2]
    op = [["ease", ["back", 1], ["front", 1], 0.04], ["gather", b, a, 1.1]]
    plan = {compact(pair(a, b)): {"raw": 1.1, "votes": {"image": 1.54}}}
    assert substitute(op, plan, "image") == [op[0], ["gather", b, a, 1.54]]
    with pytest.raises(ValueError):
        substitute(op[:1], plan, "image")
