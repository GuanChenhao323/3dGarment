from types import SimpleNamespace

import numpy as np
import pytest
from waist_clearance import Fixture, closed, hull, waist


def test_cycle():
    x = np.array(
        [[0, 1100, 100], [200, 1100, 100], [0, 1100, -100], [200, 1100, -100]], float
    )
    m = SimpleNamespace(
        x=x,
        stitch_refs=[],
        rest_2d=x[:, :2],
        edge_vertices={0: np.array([0, 1]), 1: np.array([2, 3])},
        all_seam_pairs=lambda: np.array([[0, 2], [1, 3]]),
    )
    assert waist(m)[1:] == (2, 400.0)
    m.all_seam_pairs = lambda: np.array([[0, 2]])
    with pytest.raises(ValueError):
        waist(m)


def test_probe_keeps_physical_gap():
    v = np.array(
        [
            [50, 200, 0],
            [150, 200, 0],
            [150, 200, -30],
            [147, 200, -30],
            [147, 200, -80],
            [50, 200, -80],
            [50, 200, -1],
        ],
        float,
    )
    assert closed(v, 3, 1)
    v[3, 0] -= 0.1
    assert not closed(v, 3, 1)


def test_plane():
    a = np.array([[0, 0, 0], [0, 0, 3], [4, 0, 3], [4, 0, 0]], float)
    v = np.vstack([a, a + [0, 2, 0]])
    f = np.array([[i, (i + 1) % 4, i + 4] for i in range(4)])
    assert hull(v, f, 1) == pytest.approx(14.0)


def test_fixture_after_release():
    g = Fixture.__new__(Fixture)
    g.steps = 400
    g.waist = np.array([0, 1])
    g.level = np.array([1.0, 1.0])
    x = np.array([[0, 0.99, 0.1], [0.2, 1.2, 0.3], [0, 0.9, 0]])
    np.testing.assert_array_equal(
        g.accept(x), [[0, 1, 0.1], [0.2, 1.2, 0.3], [0, 0.9, 0]]
    )
