import numpy as np
import pytest
from check_contour_proxy import METHODS, features, gap, price


def test_concavity_not_in_support():
    outer = np.array([[0.0, 0.0], [5.0, 0.0], [5.0, 4.0], [0.0, 4.0]])
    inner = np.insert(outer, 3, [2.0, 2.0], axis=0)
    a = features(outer, outer, outer)
    b = features(outer, inner, inner)
    c = features(outer + 3, inner + 3, inner + 3)
    for k in METHODS[:-1]:
        assert price(b[k], c[k], k) < 1e-8
        if k in ("curve64", "curve128"):
            assert price(b[k], a[k], k) > 0.1
        else:
            assert price(b[k], a[k], k) < 1e-8


def test_cycle_and_tied_match():
    c = np.array([[7.0, 0.0, 3.0], [1.0, 3.0, 0.0], [0.0, 2.0, 3.0]])
    p = np.array([[0, 1, 2], [2, 1, 0]])
    assert gap(c, p) == 6.0
    assert gap(c, np.vstack([p, [1, 2, 0]])) == 0.0
    assert gap(np.ones_like(c), p) == 0.0
    with pytest.raises(ValueError):
        gap(c, [])
