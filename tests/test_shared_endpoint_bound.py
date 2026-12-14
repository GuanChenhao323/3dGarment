import json
import sys
from pathlib import Path

import numpy as np
import pytest

from sewable.core.geometry import Arc, CubicBezier, Line, QuadBezier
from sewable.core.pattern import Panel, Pattern

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from seam_reach import impossible
from shared_endpoint_bound import diagnose, lower, model, worst


def chain(r=60):
    panels = {}
    for name, ys in (("a", [0, 100, 200]), ("b", [0, r]), ("c", [0, r])):
        vs = np.array([[0.0, v] for v in ys])
        ids = [(i, i + 1) for i in range(len(ys) - 1)]
        panels[name] = Panel(name, vs, ids, [Line(vs[i], vs[j]) for i, j in ids])
    return Pattern("chain", panels, []), [
        ["seam_equal", ["a", i], [name, 0]] for i, name in enumerate("bc")
    ]


def test_shared_endpoint_conflict():
    p, ops = chain()
    assert not impossible(p, ops)
    for op in ops:
        assert diagnose(p, [op])["status"] == "witness"
    r = json.loads(json.dumps(diagnose(p, ops)))
    assert r["status"] == "joint"
    assert lower(model(p, ops), r["dual"]) == pytest.approx(10)
    r["dual"]["le"].append([0, 1.0])
    with pytest.raises(ValueError):
        lower(model(p, ops), r["dual"])


def test_tolerance_and_direction():
    p, ops = chain(67)
    assert diagnose(p, ops)["status"] != "joint"
    assert diagnose(p, ops, 0)["bound"] == pytest.approx(33)
    p, ops = chain(66)
    for kind, value in (("ease", 0.52), ("gather", 100 / 66)):
        rules = [[kind, a, b, value] for _, a, b in ops]
        assert diagnose(p, rules)["status"] == "initial"
        assert (
            diagnose(p, [[kind, b, a, value] for _, a, b in ops])["status"] == "joint"
        )


def test_pinned_arc():
    p, ops = chain()
    p.panels["b"].edges[0] = Arc([0, 0], [0, 60], 50)
    assert diagnose(p, ops)["status"] == "joint"


def test_curves_fully_displaced_witness():
    rng = np.random.default_rng(608)
    for _ in range(10):
        p, ops = chain()
        a = p.panels["a"]
        a.edges = [
            QuadBezier(a.vertices[0], rng.normal(50, 20, 2), a.vertices[1]),
            CubicBezier(a.vertices[1], *rng.normal(130, 30, (2, 2)), a.vertices[2]),
        ]
        q = p.copy()
        for panel in q.panels.values():
            panel.vertices += rng.uniform(-5, 5, panel.vertices.shape)
            panel.sync_edges()
        r = diagnose(p, ops)
        assert r["status"] == "joint"
        assert lower(model(p, ops), r["dual"]) <= worst(q, ops) + 1e-6
        for op in ops:
            x, y = [q.edge(tuple(ref)).length() for ref in op[1:3]]
            op[0] = "gather"
            op.append(x / y)
        assert diagnose(p, ops)["status"] != "joint"
