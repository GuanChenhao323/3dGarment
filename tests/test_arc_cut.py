import numpy as np
import pytest

from experiments.structure import arc_cut as model
from sewable.core import Line, Panel
from sewable.gen.schema import arc_from_sagitta


def sample():
    v = np.array([[0.0, 0.0], [62.0, 0.0], [60.0, 55.0], [0.0, 53.0]])
    ends = [(i, (i + 1) % 4) for i in range(4)]
    edges = [Line(v[a], v[b]) for a, b in ends]
    edges[0] = arc_from_sagitta(v[0], v[1], -8.0)
    edges[2] = arc_from_sagitta(v[2], v[3], 45.0)
    return Panel("p", v, ends, edges)


def test_signed_sweeps():
    p = sample()
    ends = np.asarray(p.endpoints)
    u = model.angles(p)
    assert u[0] < 0 and u[2] > np.pi / 2
    pts = model.samples(p.vertices, ends, u, 50)
    a, b = model.directions(p.vertices, ends, u)
    for j, e in enumerate(p.edges):
        np.testing.assert_allclose(
            pts[j], np.stack([e.point(t) for t in np.linspace(0.0, 1.0, 51)]), atol=1e-8
        )
        np.testing.assert_allclose(a[j], model.old.unit(e.deriv(0.0)), atol=1e-8)
        np.testing.assert_allclose(
            b[(j + 1) % 4], -model.old.unit(e.deriv(1.0)), atol=1e-8
        )
        assert e.chord() == pytest.approx(e.length() * np.sinc(u[j] / np.pi))


def test_arc_certificate_includes_interior():
    p = sample()
    u = model.angles(p)
    u[0] -= 0.4
    q = model.build(p, p.vertices, u)
    bound = model.certificate(p, q)
    assert bound > 4
    for e, f in zip(p.edges, q.edges, strict=True):
        assert (
            max(
                np.abs(e.point(t) - f.point(t)).sum()
                for t in np.linspace(0.0, 1.0, 1001)
            )
            <= bound
        )
    with pytest.raises(ValueError):
        model.certificate(p, model.build(p, p.vertices, -u))


def test_crossing_guard():
    v = np.array([[0.0, 0.0], [55.0, 50.0], [0.0, 50.0], [55.0, 0.0]])
    ends = np.array([[0, 1], [1, 2], [2, 3], [3, 0]])
    pts = model.samples(v, ends, np.zeros(4), 15)
    rules = model.separators(pts, True)
    assert len(rules) == 1 and model.margins(pts, rules)[0] < 0
