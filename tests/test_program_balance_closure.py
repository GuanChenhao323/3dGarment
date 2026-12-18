import numpy as np
import pytest
from close_program_balance import Rejected, build, close, project, transform
from program_balance_tables import pass_gate

from sewable.core.geometry import Arc, CubicBezier, Line, QuadBezier
from sewable.core.pattern import Panel


def panel():
    p = np.array([[10.0, 20.0], [110.0, 20.0], [110.0, 120.0], [10.0, 120.0]])
    edges = [
        Line(p[0], p[1]),
        Arc(p[1], p[2], 80),
        QuadBezier(p[2], [60, 140], p[3]),
        CubicBezier(p[3], [0, 90], [0, 50], p[0]),
    ]
    return Panel("x", p, [(0, 1), (1, 2), (2, 3), (3, 0)], edges)


def test_weighted_projection():
    w = np.array([2.0, 4.0, 5.0])
    v = np.array([[10.0, 3.0], [20.0, 4.0], [-17.0, 3.0]])
    q = project(v, w)
    np.testing.assert_allclose(q.sum(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(
        (v - q) * w[:, None], np.tile(v.sum(axis=0) / (1 / w).sum(), (3, 1))
    )
    with pytest.raises(Rejected):
        close(v * 0, np.ones(3), w > 0)


def test_preserve_similarity():
    p = panel()
    old = [e.length() for e in p.edges]
    v = p.vertices @ np.array([[0.0, -1.5], [1.5, 0.0]]) + [12, 4]
    transform(p, v)
    np.testing.assert_allclose([e.length() for e in p.edges], np.array(old) * 1.5)
    assert p.edges[1].radius == pytest.approx(120)
    for (i, j), e in zip(p.endpoints, p.edges, strict=True):
        np.testing.assert_array_equal(e.start, v[i])
        np.testing.assert_array_equal(e.end, v[j])


def test_closure_preserves_center_and_limits_motion():
    p = panel()
    for goal in (101.0, 1000.0):
        q, _h = build(p, {0: goal})
        np.testing.assert_allclose(q.mean(axis=0), p.vertices.mean(axis=0))
        assert np.abs(q - p.vertices).sum(axis=1).max() <= 40.00001
        assert np.linalg.norm(q[1] - q[0]) > 100
    rotated = panel()
    rotated.endpoints = rotated.endpoints[1:] + rotated.endpoints[:1]
    rotated.edges = rotated.edges[1:] + rotated.edges[:1]
    np.testing.assert_allclose(
        build(rotated, {3: 101.0})[0], build(p, {0: 101.0})[0], atol=1e-8
    )


def test_gate_blocks_unfaithful_geometry():
    base = {"clean": 10, "cut": 20, "n": 500, "iou_ppm": 300000000, "f1_ppm": 300000000}
    by = dict.fromkeys(("blind", "raw", "shift"), base)
    assert not pass_gate(base, by)
    better = {**base, "clean": 11}
    assert pass_gate(better, by)
    assert not pass_gate({**better, "f1_ppm": 297499999}, by)
    assert not pass_gate({**better, "cut": 21}, by)
