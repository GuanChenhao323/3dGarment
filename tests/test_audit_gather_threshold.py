import numpy as np
import pytest
from audit_gather_threshold import CLOSE, OPEN, labels, optimum, summarize


def test_only_openers_and_direction():
    t = np.array([OPEN, OPEN + 1, CLOSE, OPEN + 2])
    a = np.array([[3, 0.2], [4, 0.4], [0, 0], [0, 0]])
    b = np.array([[1, 0.08], [3, 0.4], [0, 0], [0, 0]])
    x, y = labels(t, a, b)
    rows, c = summarize(x, y)
    assert rows[4]["n"] == 3 and rows[4]["reverse"] == 1 and rows[4]["errors"] == 2
    assert c == 0.08 and rows[-1]["errors"] == 1
    b[2] = [1, 0.04]
    with pytest.raises(ValueError):
        labels(t, a, b)


def test_same_length_is_indivisible():
    a = np.array([[3, 0.12], [0, 0], [4, 0.15]])
    b = np.array([[3, 0.2], [3, 0.2], [0, 0]])
    assert optimum(a, b) == (None, 2)
    assert optimum(a, np.zeros_like(b)) == (None, 2)


def test_exact_against_brute_force():
    rng = np.random.default_rng(17)
    for n in range(1, 70):
        a, b = [rng.integers(0, 5, (n, 2)) for _ in range(2)]
        costs = []
        for t in range(6):
            out = np.where((b[:, 0] > 0) & (b[:, 1] >= t), 4 - b[:, 0] % 2, 0)
            costs.append(int((out != np.where(a[:, 0] >= 3, a[:, 0], 0)).sum()))
        assert optimum(a, b)[1] == min(costs)
