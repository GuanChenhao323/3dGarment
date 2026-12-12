import numpy as np
import protected_projection as s
import pytest

from sewable.core.geometry import Arc, QuadBezier
from tests.test_free_boundary_lengths import sample


def original():
    return {"status": "ok", "step": {"factor": 0.0, "solution": None}}


def test_recover_compatible():
    p, ops = sample()
    p.panels["a"].edges[1] = QuadBezier([100, 0], [108, 30], [100, 60])
    p.panels["b"].edges[1] = Arc([130, 0], [130, 60], 52.0)
    row = s.refine(p, ops, original(), {}, [], False)
    assert row["status"] == "changed" and row["count"] == 2
    q = s.restore(p, **row["step"])
    assert max(s.residual(q, t) for t in ops) < 3
    for name in p.panels:
        for i in range(4):
            for u in np.linspace(0, 1, 31):
                assert (
                    abs(q.edge((name, i)).point(u) - p.edge((name, i)).point(u)).sum()
                    <= 10.00001
                )
    second = s.refine(p, ops, {"status": "ok", "step": row["step"]}, {}, [], False)
    assert second["step"] is None


def test_posterior_guards():
    p, ops = sample()
    grid = np.array([1.15, 1.3, 1.45])
    probs = {0: np.array([0.48, 0.04, 0.48])}
    ops[0] = ["gather", ("b", 0), ("a", 0), 1.3]
    assert sum(s.quantiles(probs[0], grid).values()) == 9
    assert s.quantiles(probs[0], grid)[1.3] == 1
    for risk in (True, False):
        r = s.refine(p, ops, original(), probs, grid, risk)
        assert r["count"] == 1
        q = s.restore(p, **r["step"])
        assert max(s.residual(q, t) for t in ops) <= 3
    with pytest.raises(ValueError):
        s.quantiles(probs[0] * 0.9, grid)


def test_choose_by_realized_probability():
    p, _ = sample()
    t = ["gather", ("b", 0), ("a", 0), 1.15]
    grid = np.array([1.1, 1.15, 1.3])
    probs = {0: np.array([0.21, 0.56, 0.23])}
    r = s.refine(p, [t], original(), probs, grid, True)
    assert r["status"] == "changed" and r["expected"] > 0.3
    assert s.residual(s.restore(p, **r["step"]), t) <= 3
    assert s.values(p, [t], probs, grid)[0] == pytest.approx(0.23)
    assert s.refine(p, [], original(), {}, grid, False)["status"] == "constant"
