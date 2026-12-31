import numpy as np
import pytest

from experiments.structure import fidelity_survival as fs


def test_margins_and_zero_area():
    u = fs.UNIT
    a = [[1, u, 0], [1, u, u // 2], [0, u, u]]
    b = [[0, 0, 0], [1, u // 2, u], [0, 0, 0]]
    r = fs.compare(a, b)
    assert r["net"] == 1 and r["min"] == -1 and r["max"] == 2
    assert r["positive_area"] == r["negative_area"] == u**2 // 4
    assert r["integral_sum"] == 0
    g = {(v["iou"], v["f1"]): v for v in fs.grid(a, b)}
    assert g[u, u // 2]["gain"] == 1 and g[u, 0]["gain"] == 2
    z = fs.compare([[0, u, u]], [[0, u, u]])
    assert z["tie_area"] == u**2 and z["max"] == z["min"] == 0


def test_brute_force_small_square():
    rng = np.random.default_rng(44)
    d = fs.UNIT // 10
    for _ in range(20):
        a, b = rng.integers(0, [2, 11, 11], size=(2, 11, 3)) * np.array([1, d, d])
        r = fs.compare(a, b)

        def count(q, i, j):
            return int(((q[:, 0] == 1) & (q[:, 1] >= i * d) & (q[:, 2] >= j * d)).sum())

        z = np.array(
            [[count(a, i, j) - count(b, i, j) for j in range(11)] for i in range(11)]
        )
        assert r["min"] == z.min() and r["max"] == z.max()
        assert r["positive_area"] == (z[1:, 1:] > 0).sum(dtype=np.int64) * d * d
        assert r["negative_area"] == (z[1:, 1:] < 0).sum(dtype=np.int64) * d * d
        assert r["integral_sum"] == z[1:, 1:].sum(dtype=np.int64) * d * d


def test_reject_invalid():
    for row in ([2, 0, 0], [1, 0, -1], [1, 0, fs.UNIT + 1], [1, 0, 0.9]):
        with pytest.raises(ValueError):
            fs.checked([row])
    with pytest.raises(ValueError):
        fs.compare([[1, 0, 0]], [[0, 0, 0]] * 2)
