import pytest
from count_seam_hits import extend, optimize
from free_boundary_lengths import restore
from solve_local_seam_graph import residual

from tests.test_free_boundary_lengths import sample


def unchanged():
    return {"status": "ok", "step": {"solution": None, "factor": 0.0}}


def test_count_and_guard():
    p, ops = sample()
    r = extend(p, ops, unchanged())
    assert (r["reason"], r["gain"]) == ("accepted", 2)
    q = restore(p, **r["event"]["step"])
    assert max(residual(q, t) for t in ops) <= 3
    assert extend(p, ops, r["event"])["reason"] == "complete"


def test_strict_radius_and_impossible_pair():
    p, ops = sample()
    sol = optimize(p, ops)
    assert sol["radius"] == pytest.approx((30 - 2.99) / 4)
    blocked = ["gather", ("b", 0), ("a", 0), 3.0]
    assert optimize(p, [blocked]) is None
    r = extend(p, [blocked], unchanged())
    assert r["reason"] == "no_gain"
    assert r["event"] == unchanged()


def test_retain_already_satisfied():
    p, ops = sample()
    t = ["gather", ("b", 0), ("a", 0), 1.30]
    r = extend(p, [t, ops[1]], unchanged())
    q = restore(p, **r["event"]["step"])
    assert r["gain"] == 1 and residual(q, t) < 1e-5
