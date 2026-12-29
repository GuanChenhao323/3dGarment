import numpy as np
import pytest

from experiments.structure.cut_reflection import flags, hull, reflect
from sewable.core import CubicBezier, Line, Panel, QuadBezier
from sewable.gen.schema import arc_from_sagitta


def fixture():
    v = np.array([[0.0, 0.0], [40.0, 0.0], [70.0, 30.0], [0.0, 55.0]])
    ends = [(j, (j + 1) % 4) for j in range(4)]
    edges = [Line(v[a], v[b]) for a, b in ends]
    edges[0] = QuadBezier(v[0], [20.0, 3.0], v[1])
    edges[3] = CubicBezier(v[3], [4.0, 36.0], [4.0, 18.0], v[0])
    return Panel("p", v, ends, edges)


def test_endpoint_and_curve_preservation():
    p = fixture()
    assert not flags(p)
    for start in range(4):
        for n in range(1, 4):
            q = reflect(p, start, n)
            assert q is not p
            np.testing.assert_array_equal(
                q.vertices[[start, (start + n) % 4]],
                p.vertices[[start, (start + n) % 4]],
            )
            assert hull(p, reflect(q, start, n)) < 1e-9
            for e, f in zip(p.edges, q.edges, strict=True):
                assert abs(e.length() - f.length()) < 1e-8
                for t in np.linspace(0.0, 1.0, 10):
                    assert np.abs(e.point(t) - f.point(t)).sum() <= hull(p, q) + 1e-9
    assert hull(p, reflect(p, 0, 1)) == pytest.approx(6.0)
    assert hull(p, reflect(p, 3, 1)) == pytest.approx(8.0)


def test_do_not_reflect_arcs():
    p = fixture()
    p.edges[1] = arc_from_sagitta(p.vertices[1], p.vertices[2], 6.4)
    assert reflect(p, 0, 2) is None
    assert reflect(p, 1, 1) is None
    with pytest.raises(ValueError):
        reflect(p, 0, 4)
