import numpy as np
import pytest
from limit_vertex_motion import bounded, zero_mean_l1


def test_projection_variational_condition():
    rng = np.random.default_rng(1212)
    for n in (3, 4, 17, 90):
        x = rng.normal(size=(n, 2)) * 250
        u = zero_mean_l1(x)
        assert abs(u).sum(axis=1).max() <= 10.000001
        np.testing.assert_allclose(u.mean(0), 0, atol=1e-9)
        np.testing.assert_allclose(zero_mean_l1(u), u, atol=1e-9)
        np.testing.assert_allclose(zero_mean_l1(x + [100, 200]), u, atol=1e-9)
        for _ in range(12):
            w = zero_mean_l1(rng.normal(size=x.shape) * 500)
            assert ((x - u) * (w - u)).sum() <= 1e-6


def test_known_solution():
    x = np.array([[100, 0], [0, 0], [0, 0]])
    np.testing.assert_allclose(zero_mean_l1(x), [[10, 0], [-5, 0], [-5, 0]], atol=1e-9)
    np.testing.assert_array_equal(zero_mean_l1(x, 0), 0)
    for bad in ([[np.inf, 0]], [], [[0, 1, 2]]):
        with pytest.raises(ValueError):
            zero_mean_l1(bad)


def test_bounded_geometry():
    p = {"name": "p", "place": [], "edges": [], "verts": [[20, 50], [30, 10], [0, 5]]}
    a = {"meta": {}, "stitches": [], "panels": [p]}
    q = dict(p, verts=[[120, 50], [30, 10], [0, 5]])
    b = dict(a, panels=[q])
    np.testing.assert_allclose(
        bounded(a, b)["panels"][0]["verts"], [[30, 50], [25, 10], [-5, 5]]
    )
    assert q["verts"][0] == [120, 50]
    with pytest.raises(ValueError):
        bounded(a, dict(b, stitches=[1]))
