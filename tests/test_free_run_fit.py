import numpy as np

from experiments.structure import free_run_fit as alg
from sewable.core.geometry import Line
from sewable.core.pattern import Panel, Pattern, Stitch


def square():
    verts = np.array([[0.0, 0], [100.0, 0], [100.0, 100.0], [0.0, 100.0]])
    ep = [(j, (j + 1) % 4) for j in range(4)]
    return Pattern(
        "demo",
        {"x": Panel("x", verts, ep, [Line(verts[a], verts[b]) for a, b in ep])},
        [Stitch(("x", 0), ("x", 2), True)],
    )


def test_split_preserves_sewn_addresses():
    p = square()
    z = alg.change(p, p, [["x", [1], [2.0, 3.0]]], False)
    assert z["peak_um"] == 0 and len(z["patches"]) == 1
    q = alg.rebuild(p, z["patches"])
    assert q.stitches[0].b == ("x", 3)
    np.testing.assert_allclose(q.panels["x"].vertices[2], [100.0, 40.0])
    assert alg.geom.signature(alg.geom.system(p)) == alg.geom.signature(
        alg.geom.system(q)
    )
    reason, req = alg.suggest(p, q)
    assert reason == "proposed" and len(req) == 1
    z = alg.change(q, q, [["x", [1, 2], [100.0]]], False)
    assert len(alg.rebuild(q, z["patches"]).panels["x"].edges) == 4


def test_guards():
    p = square()
    a = p.panels["x"].edges
    assert alg.fit(a[:1], a[:1], [0.0], False) is None
    assert alg.fit(a[:2], a[:2], [1.0], False) is None
    assert alg.suggest(p, None) == ("rejected", [])
    assert alg.suggest(p, p) == ("same", [])
