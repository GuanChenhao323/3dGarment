from types import SimpleNamespace

import numpy as np
import pytest

from experiments.structure import local_identity as s


def test_tie_and_orientation(monkeypatch):
    p = SimpleNamespace(panels=["left", "right"])
    monkeypatch.setattr(s.near, "cost", lambda *_: np.array([[3.0, 2.0], [1.0, 1.0]]))
    assert s.alerts(p, p) == ["left"]


def test_forbid_one_panel_mask_at_a_time():
    x, y, z = ("a", 1), ("a", 3), ("b", 4)
    cost = {x: 1.0, y: 2.0, z: 0.5}
    forbid = s.exclusions(cost, set(), ["a"])
    assert s.proj.minimum(cost, forbid) == {x}
    forbid += s.exclusions(cost, {x, z}, ["a"])
    assert s.proj.minimum(cost, forbid) == {y}
    with pytest.raises(ValueError):
        s.exclusions(cost, {x, y}, ["a"])


def test_shared_join_can_force_rollback_on_another_panel():
    x, y = ("a", 0), ("b", 0)
    cost = {x: 1.0, y: 3.0}
    forbid = s.exclusions(cost, set(), ["a"]) + [{x: 1, y: 0}]
    assert s.proj.minimum(cost, forbid) == {x, y}


def test_actual_panel_reversal_retains_independent_progress():
    from itertools import product

    from tests.test_protect_raw import shapes

    p, _, ops, aux = shapes()
    z = p.copy()
    for k, d in (("a", 8), ("b", 2), ("d", -4)):
        z.panels[k].vertices[1:3, 0] += d
        z.panels[k].sync_edges()
    names = s.alerts(p, z)
    assert names == ["a"]
    states = {"emitted": (z, ops), "procedure": (z, aux)}
    plan = s.local(p, z, states, names)
    assert not plan["fallback"]
    keep = set(plan["keep"])
    assert {("d", 1), ("d", 2)} <= keep
    result = s.proj.restore(p, z, keep)
    assert not s.alerts(p, result)
    assert not s.safe.losses(p, result, aux)[1]
    assert s.proj.errors(result, ops)[1] < s.proj.errors(p, ops)[1]
    # Exhaust every mask to check optimality independently of the linear model.
    cost = s.proj.travel(p, z)
    best = 0
    for mask in product((0, 1), repeat=len(cost)):
        keys = {k for k, b in zip(cost, mask, strict=True) if b}
        q = s.proj.restore(p, z, keys)
        if s.alerts(p, q) or any(s.safe.losses(p, q, v)[1] for v in (ops, aux)):
            continue
        best = max(best, sum(cost[k] for k in keys))
    assert sum(cost[k] for k in keep) == best
