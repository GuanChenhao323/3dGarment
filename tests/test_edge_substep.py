import numpy as np
import pytest

from experiments.assembly import edge_substep as e


def data():
    start = np.array([[0, -1, 0], [0, 1, 0], [-1, 0, 1], [1, 0, 1]], float)
    x = start.copy()
    x[2:, 2] = -1
    return start, x, {((0, 1), (2, 3)): 0.5}


def test_side_and_material_gap():
    a, x, edges = data()
    y, cap, motion = e.apply("project", a, x, np.ones(4), edges, 0.2)
    assert cap == 2 and motion == pytest.approx(0.6)
    np.testing.assert_allclose(y[:2, 2], -0.6)
    np.testing.assert_allclose(y[2:, 2], -0.4)
    np.testing.assert_allclose(y.sum(axis=0), x.sum(axis=0))
    for perm in ([2, 3, 0, 1], [1, 0, 2, 3], [3, 2, 1, 0]):
        z, _, _ = e.apply("project", a[perm], x[perm], np.ones(4), edges, 0.2)
        np.testing.assert_allclose(z, y[perm], atol=1e-12)


def test_budget_and_immobile():
    a, x, edges = data()
    w = np.array([0.0, 0.0, 1.0, 1.0])
    y, cap, motion = e.apply("project", a, x, w, edges, 9)
    assert motion == pytest.approx(cap)
    np.testing.assert_allclose(y, a)
    for mode in e.MODES:
        np.testing.assert_array_equal(e.apply(mode, a, x, w, {}, 0.1)[0], x)
    np.testing.assert_array_equal(e.apply("restore", a, x, w, edges, 0.1)[0], a)


def test_unique_primitive_for_two_faces():
    a = np.array(
        [
            [0, 0, 0],
            [4, 0, 0],
            [0, 4, 0],
            [-1, 1, -1],
            [-1, 1, 1],
            [-3, 2, 0.5],
            [-2, 2, 0.5],
        ],
        float,
    )
    b = a.copy()
    b[3:, 0] += 2
    faces = np.array([[0, 1, 2], [3, 4, 5], [4, 3, 6]])
    edges, types = e.select(a, b, faces, [(0, 1), (0, 2)])
    assert types == {"ee": 2} and edges == {((0, 2), (3, 4)): 0.5}


def test_keep_new_pairs_and_recurrence():
    base = {
        "immediate": [[1, 2]],
        "terminal": [[1, 2], [3, 4]],
        "gap": 1.0,
        "motion": 0,
    }
    row = dict(base, immediate=[], terminal=[[3, 4]])
    assert e.score(base, row, {(1, 2)})["clean"] == 1
    assert not e.score(base, dict(row, gap=1.11), {(1, 2)})["clean"]
    assert not e.score(base, dict(row, terminal=[[2, 4]]), {(1, 2)})["clean"]
    assert e.score(base, dict(row, terminal=[[1, 2]]), {(1, 2)})["recurrence"] == 1
