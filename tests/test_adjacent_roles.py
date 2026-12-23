import numpy as np
import pytest

from experiments.structure import predict_adjacent_roles as s


def edge(q="", n=0, f=0, c=0):
    return ("L", q, n, f, c)


def test_cyclic_neighbor_order_no_label_leak():
    a = (edge("b", 1, 1), edge(), edge("b", 2))
    b = (edge("a", 1, 1), edge("a", 2), edge())
    first = list(s.describe([("a", a), ("b", b)]))
    assert first[0][1][0] == (3, 3, 2)
    assert first[0][1][1] == (((2, 0), (0, 0)), ((0, 0), (2, 0)))

    def rotate(v):
        return tuple((*t[:4], 3) for t in v[1:] + v[:1])

    other = list(s.describe([("b", rotate(b)), ("a", rotate(a))]))
    assert [r[:2] for r in other] == [r[:2] for r in first]
    assert {r[2] for r in other} == {3}
    with pytest.raises(ValueError, match="Unpaired"):
        list(s.describe([("a", a)]))


def test_loop_and_intercept():
    v = (edge("a", 1), edge(), edge("a", -1))
    ((k, x, c),) = s.describe([("a", v)])
    assert k == ("a", "a", 1, 0) and x[0] == (3, 3, 1) and not c
    assert x[1][0] == ((1, 0), (0, 0))
    assert x[1][1] == ((0, 0), (1, 0))


def test_shrinkage_and_residual():
    a = (1, 2, 3)
    b = (1, 5, 6)
    f = s.Conditional([(0, a, 0), (1, b, 3)], np.eye(2))
    pri = f.prior(a)
    assert np.allclose(pri.sum(1), 1)
    assert pri[0, 0] == pri[1, 0] == 0.5
    assert np.isclose(pri[2, 0], (1 + 12 * 7 / 13) / 13)
    assert f.vote(a, 0) == [0, 0, 0, 0, 3]
    assert f.vote(b, 1) == [3, 3, 3, 3, 0]
    assert np.allclose(f.prior((0, 0, 0))[:, 3], 0.5)
    assert s.Conditional([(0, a, 2)], np.eye(2)).vote(b, 1) == [2] * 5
    with pytest.raises(ValueError, match="Repeated"):
        s.Conditional([(0, a, 0), (0, b, 3)], np.eye(2))
