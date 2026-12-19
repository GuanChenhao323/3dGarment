import numpy as np
import pytest
from select_graph_ridge import choose, fit, grouping


def test_ridge_agrees_with_augmented_least_squares():
    x = np.array([[1, 2, 2], [2, 3, 5], [4, 5, 4], [3, 4, 1]])
    y = np.eye(4)
    c, m, w, l = fit(x, y)
    design = np.vstack((x - c, np.eye(3) * np.sqrt(l)))
    v = np.linalg.lstsq(design, np.vstack((y - m, np.zeros((3, 4)))), rcond=None)[0]
    assert w == pytest.approx(v)
    assert l == pytest.approx(x.var(0).sum() * len(x) / 3)
    assert w.sum(1) == pytest.approx(np.zeros(3))


def test_categories_include_free_panels_and_group_multiple_edges():
    ix, states = grouping(
        [("a",), ("a", "b")],
        [[(), (0,), (1, 0), (0, 1)], [(), ((1, 2, 3),), ((2, 1, 0),)]],
    )
    assert ix.tolist() == [0, 1, 2, 2, 3, 4, 4]
    assert states[1] == [["a"], 0] and states[0] == [["a"], None]
    rows = np.array([[0, 3], [1, 4], [1, 4], [2, 4]])
    a, b = choose(rows, [0, 1, 3, 0, 1], [2, 0, 0, 1, 0], [0] * 5)
    assert a == {"first": 0, "plurality": 1, "ridge": 3, "rotated": 0, "prior": 0}
    assert b["plurality"] == [1, 2, 2, 1]
