import json

import numpy as np
import pytest

from experiments.structure import mobile_bounds as mb
from sewable.core.geometry import Arc, CubicBezier, QuadBezier
from tests.test_shared_endpoint_bound import chain, worst


def test_mobile_shared_conflict():
    p, ops = chain()
    assert max(mb.isolated(p, ops)) < 1e-6
    result = json.loads(json.dumps(mb.diagnose(p, ops)))
    assert result["state"] == "coupled"
    assert mb.replay(p, ops, result) == pytest.approx(10.0)
    result["dual"]["le"].append([0, 0.2])
    with pytest.raises(ValueError):
        mb.replay(p, ops, result)
    p, ops = chain(67)
    assert mb.diagnose(p, ops)["state"] == "open"
    p, ops = chain(30)
    assert mb.diagnose(p, ops)["state"] == "isolated"


def test_full_controls():
    rng = np.random.default_rng(270)
    for _ in range(5):
        p, ops = chain()
        a = p.panels["a"]
        a.edges = [
            QuadBezier(a.vertices[0], [40, 20], a.vertices[1]),
            CubicBezier(a.vertices[1], [0, 150], [30, 180], a.vertices[2]),
        ]
        for edge in a.edges:
            grid, vals = mb.samples(edge)
            for i, v in zip(grid, vals, strict=True):
                assert type(edge)(
                    *(np.array(edge.pts) + mb.CORNERS[i])
                ).length() == pytest.approx(v)
        q = p.copy()
        for panel in q.panels.values():
            panel.vertices += rng.uniform(-5, 5, panel.vertices.shape)
            panel.sync_edges()
            for edge in panel.edges:
                for x in edge.pts[1:-1]:
                    x += rng.uniform(-5, 5, 2)
        proof = mb.diagnose(p, ops)
        assert mb.replay(p, ops, proof) <= worst(q, ops) + 1e-6
        for op in ops:
            x, y = [q.edge(tuple(r)).length() for r in op[1:3]]
            op[0] = "gather"
            op.append(x / y)
        assert mb.diagnose(p, ops)["state"] == "open"


def test_fixed_arc_and_direction():
    p, ops = chain()
    p.panels["b"].edges[0] = Arc([0, 0], [0, 60], 50)
    v = p.edge(("b", 0)).length()
    assert mb.interval(p.edge(("b", 0))) == (v, v)
    x, y = ops[1][1:]
    assert mb.diagnose(p, [["ease", x, y, 0.8]])["state"] == "open"
    assert mb.diagnose(p, [["gather", y, x, 1.5]])["state"] == "isolated"
