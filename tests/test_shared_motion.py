import json

import numpy as np
import pytest
from shared_endpoint_bound import worst

from experiments.structure.shared_motion import (
    checked_bound,
    conflict,
    refine,
    replay,
    serialize,
    shifted,
    step,
)
from sewable.core.geometry import Arc, Line
from sewable.core.pattern import Panel, Pattern


def fixture(r, extra=False):
    panels = {}
    for k, ys in (
        ("a", [0, 100, 200]),
        ("b", [0, r]),
        ("c", [0, r]),
        ("d", [0, 50, 100]),
    ):
        v = np.array([[0.0, z] for z in ys])
        ids = [(i, i + 1) for i in range(len(v) - 1)]
        panels[k] = Panel(k, v, ids, [Line(v[i], v[j]) for i, j in ids])
    ops = [["seam_equal", ["a", j], [k, 0]] for j, k in enumerate("bc")]
    if extra:
        ops.insert(1, ["seam_equal", ["d", 0], ["d", 1]])
    return Pattern("chain", panels, []), ops


def test_shrunk_proof_and_single_seam_witnesses():
    p, ops = fixture(60, True)
    a = conflict(p, ops, checked_bound(p, ops))
    assert a["status"] == "shared" and a["ids"] == [0, 2]
    assert a["proof"]["bound"] == pytest.approx(10)
    for t in a["singles"]:
        q = replay(p, t["moves"])
        assert worst(q, [ops[t["index"]]]) <= 3 < worst(q, ops)


def test_cumulative_budget_and_replay():
    p, ops = fixture(68)
    seed = shifted(p, {("a", 0): np.array([0.0, 7.0])})
    q, rec = refine(p, ops, seed)
    assert rec["first"]["valid"] and worst(q, ops) <= 3
    restored = replay(p, json.loads(json.dumps(serialize(p, q))))
    assert worst(restored, ops) == pytest.approx(worst(q, ops))
    assert p.panels["a"].vertices[0, 1] == 0
    with pytest.raises(ValueError):
        replay(p, [["a", 0, [6.0, 5.0]]])
    with pytest.raises(ValueError):
        replay(p, [["a", 0, [0.0, 1.0]]] * 2)


def test_pinned_and_zero_budget():
    p, ops = fixture(65)
    assert serialize(p, step(p, p, ops, budget=0)) == []
    p.panels["b"].edges[0] = Arc([0, 0], [0, 65], 60)
    assert all(k != "b" for k, _, _ in serialize(p, step(p, p, ops)))
    with pytest.raises(ValueError):
        replay(p, [["b", 0, [0.0, 1.0]]])
