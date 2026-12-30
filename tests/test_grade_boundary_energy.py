import pytest

from experiments.structure.grade_boundary_energy import METRICS, decision, measure


def test_rejections_remain_failures():
    r = measure({"failure": "node_limit"}, None, None)
    assert r["failed"] and sum(r.values()) == 1 and set(r) == set(METRICS)
    with pytest.raises(ValueError):
        measure({}, None, None)


def test_thresholds_are_independent():
    t = {("novel", "height"): {"capacity": 20, "oriented": 6}}
    for k in ("joint", "marginal"):
        t["novel", k] = {"capacity": 22, "oriented": 8, "exact": 6, "incidence": 10}
        t["all", k] = {"oriented": 318, "failed": 0}
    assert all(r["draw"] and not r["prefer_joint"] for r in decision(t))
    t["novel", "marginal"]["exact"] = 4
    t["all", "joint"]["failed"] = 1
    assert all(not r["draw"] and r["prefer_joint"] for r in decision(t))
    t["all", "marginal"]["oriented"] = 324
    assert not any(r["prefer_joint"] for r in decision(t))
