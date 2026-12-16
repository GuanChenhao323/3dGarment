import numpy as np
from rigid_panel_links import intersections, repair, rotate, variants

from sewable.gen.schema import _decode_panel


def test_intersections():
    a = np.array([0.0, 0.0])
    b = np.array([6.0, 0.0])
    assert np.allclose(list(intersections(a, b, 5, 5)), [[3, 4], [3, -4]])
    assert not list(intersections(a, b, 2, 1))
    assert not list(intersections(a, b, 8, 1))


def test_rigid_curves():
    v = np.array([[0.0, 0.0], [50.0, 4.0], [45.0, 62.0], [0.0, 60.0]])
    panel = {
        "name": "test",
        "verts": v.tolist(),
        "edges": [
            ["line"],
            ["arc", 8.0],
            ["quad", [2.0, -3.0]],
            ["cubic", [6.0, -12.0], [3.0, 15.0]],
        ],
    }
    p = _decode_panel(panel, [], 0)
    count = 0
    for w in variants(v):
        b, d = rotate(panel, w)
        q = _decode_panel(d, [], 0)
        for x, y in zip(p.edges, q.edges, strict=True):
            assert abs(x.length() - y.length()) < 1e-7
            assert (
                np.max(
                    np.abs(
                        np.array(
                            [x.point(t) - y.point(t) for t in np.linspace(0, 1, 51)]
                        )
                    ).sum(axis=1)
                )
                <= b + 1e-7
            )
        count += 1
    assert count > 10


def test_triangle():
    assert repair({"verts": [[1, 0], [0, 1], [0, 0]]}) == (None, 0, 0.0)
