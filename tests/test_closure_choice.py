import itertools

import numpy as np
import pytest
from closure_choice import TARGET, choose, path
from free_boundary_lengths import restore
from solve_local_seam_graph import residual

from sewable.core.geometry import Arc, QuadBezier
from tests.test_free_boundary_lengths import sample


def states(curved=False):
    p, ops = sample()
    q = p.copy()
    for name, w in [("a", 106.0), ("b", 115.0), ("c", 88.0)]:
        panel = q.panels[name]
        panel.vertices[1:3, 0] = w
        panel.sync_edges()
    if curved:
        for d in (p, q):
            a = d.panels["a"]
            a.edges[0] = QuadBezier(a.vertices[0], [50.0, -20.0], a.vertices[1])
            b = d.panels["b"]
            b.edges[1] = Arc(b.vertices[1], b.vertices[2], 52.0)
        ops[0] = ["gather", ("b", 0), ("a", 0), 1.2]
        ops[1] = ["ease", ("a", 2), ("c", 0), 0.16]
    return [p, q], ops


def verify(states, ops, result):
    mid = states[0].copy()
    for k, i in result["choice"].items():
        mid.panels[k] = states[i].copy().panels[k]
    q = restore(mid, **result["step"])
    assert all(residual(q, o) <= TARGET + 1e-5 for o in ops)
    costs = path(states[0], mid, q)
    assert sum(costs.values()) == pytest.approx(result["objective"], abs=1e-5)
    for k, panel in mid.panels.items():
        for j, e in enumerate(panel.edges):
            for t in np.linspace(0, 1, 12):
                assert abs(e.point(t) - q.edge((k, j)).point(t)).sum() <= 10.00001


@pytest.mark.parametrize("curved", [True, False])
@pytest.mark.parametrize("shared", [True, False])
def test_exact_against_fixed_enumeration(curved, shared):
    ps, ops = states(curved)
    best = choose(ps, ops, 40.0, shared)
    assert best["status"] == "ok"
    verify(ps, ops, best)
    costs = []
    for order in itertools.product(range(2), repeat=3):
        if shared and len(set(order)) > 1:
            continue
        r = choose(ps, ops, 40.0, fix=dict(zip("abc", order, strict=True)))
        if r["status"] == "ok":
            verify(ps, ops, r)
            costs.append(r["objective"])
        else:
            assert r["status"] == "infeasible"
    assert min(costs) == pytest.approx(best["objective"], abs=1e-5)


def test_cap_and_ties():
    ps, ops = states()
    assert choose(ps, ops, 0.0)["status"] == "infeasible"
    p = ps[0]
    assert choose([p, p], ops, 20.0)["objective"] == pytest.approx(
        choose([p], ops, 20.0)["objective"]
    )
    with pytest.raises(ValueError):
        choose(ps, ops, float("nan"))
    with pytest.raises(ValueError):
        choose(ps, [["seam_equal", ("a", 1), ("b", 0)]], 10)
    with pytest.raises(ValueError):
        choose(ps, ops, 40, fix={"a": 0})
