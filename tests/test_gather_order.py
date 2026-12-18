import numpy as np
from read_gather_order import log_fit


def test_log_estimates_are_conditional_and_clipped():
    x = np.array([[-1.0], [1.0], [-1.0], [1.0]])
    y = [1.1, 2.2, 1.1, 2.2]
    v = log_fit(x, np.array([[-100.0], [100.0]]), y)
    assert np.allclose(v[:, 0], [1.1, 2.2])
    assert np.allclose(v[:, 2], np.sqrt(1.1 * 2.2))
    assert np.allclose(v[:, 0], v[:, 1])
    w = log_fit(x[:2], x[:2], y[:2])
    assert w[0, 0] < w[1, 0] and w[0, 1] > w[1, 1]


def test_order_never_uses_a_case_twice_and_respects_reference():
    from grade_gather_order import disjoint, match

    def event(t, k):
        return {"value": t, "length": 100, "predicted": "p", "reference": k}

    def row(i, t, k):
        return {"rank": i, "events": [event(t, k)]}

    rows = [row(1, 1.3, "x"), row(2, 1.8, "y"), row(3, 2.1, "x"), row(4, 2.4, "y")]
    assert [v[:2] for v in match(rows, True)] == [(1, 3), (2, 4)]
    assert [v[:2] for v in match(rows, False)] == [(1, 2), (3, 4)]
    assert not disjoint(event(1.3, "x"), event(1.32, "x"))


def test_ties_and_direction():
    from grade_gather_order import sign
    from grade_gather_order import test_p as pvalue

    assert sign(1, 1 + 1e-12) == 0
    assert sign(1.2, 2.0) == -1
    assert pvalue(0, 0) == 1 and pvalue(5, 0) < 0.05
