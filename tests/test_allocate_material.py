import numpy as np
from allocate_material import choose


def test_vertex_jacobian():
    size = np.array([[100.0, 100.0], [100.0, 100.0], [20.0, 40.0]])
    w = np.array([[2.0, 1.0], [1.0, 2.0], [1.0, 1.0]])
    center = np.array([[120.0, 60.0], [60.0, 120.0], [30.0, 30.0]])

    def xy(g):
        return np.array([g[0, 1] + g[1, 0]])

    result = choose(size, w, center, xy, np.array([200.0]))
    assert result["donor"].tolist() == [[100, 50], [50, 100], [30, 30]]
    assert result["receiver"].tolist() == [[200, 100], [100, 200], [30, 30]]
    for v in result.values():
        assert np.allclose(v[:, 0] / w[:, 0], v[:, 1] / w[:, 1])
        assert v[2].tolist() == [30, 30]
    assert np.allclose(result["outline"][:2], w[:2] * (60 + 80 / 7))


def test_box_and_descent():
    size = np.array([[200.0, 100.0], [50.0, 100.0]])
    w = np.array([[2.0, 1.0], [2.0, 1.0]])
    center = np.array([[200.0, 100.0], [80.0, 40.0]])
    result = choose(size, w, center, lambda g: g, np.full_like(size, 10000.0))
    assert np.allclose(result["outline"], [[200, 100], [200, 100]])
    result = choose(size, w, center, lambda g: g, center)
    assert np.array_equal(result["outline"], center)
