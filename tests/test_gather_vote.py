import numpy as np
import pytest

from experiments.structure import gather_vote as v


def test_bounds():
    assert v.bounds([1.5, 1.8], [30, 36]) == pytest.approx((1.65, 1.65))
    assert v.bounds([1.5], [0]) == (1.1, 3)
    a, b = v.bounds([1.5, 1.8], [60, 60])
    assert a > b
    with pytest.raises(ValueError):
        v.bounds([1.5], [-1])


def test_modes():
    assert v.mode([[1.1, 1.6], [1.6, 2], [2.8, 2.4]], 0) == (1.6, 2)
    assert v.mode([[1.8, 2.2], [1.2, 1.4]], np.log(2)) == (2.0, 1)
    assert v.mode([[2, 1]], 0) == (None, 0)
    g = np.random.default_rng(267)
    for _ in range(50):
        z = np.sort(g.uniform(1.1, 3, (25, 2)), axis=1)
        x, n = v.mode(z, 0)
        assert n == max(np.sum((z[:, 0] <= u) & (u <= z[:, 1])) for u in z.flatten())
        assert np.sum((z[:, 0] <= x) & (x <= z[:, 1])) == n


def test_local_rank():
    x = np.zeros((40, 1440))
    x[:8, :120] = 1
    assert v.neighbors(x, x[9], 0).tolist() == list(range(8, 40))
    assert v.neighbors(x, x[9], 3).tolist() == list(range(32))
    assert v.neighbors(x[:3], x[9], None).tolist() == [0, 1, 2]


def test_original_stitch_order_is_independent_of_flip():
    for code in (5, 6):
        for flag in range(4):
            sorted_pair = ("front", "waist")
            raw = sorted_pair[::-1] if flag >= 2 else sorted_pair
            d = v.donor(code, flag)
            assert raw[code - 5] == sorted_pair[d]
            assert raw[6 - code] == sorted_pair[1 - d]
    assert v.donor(5, 0) == v.donor(6, 3)
    with pytest.raises(ValueError):
        v.donor(3, 0)
