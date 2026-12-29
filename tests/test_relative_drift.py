import pytest
from free_boundary_lengths import restore
from guard_cut_geometry import failures
from solve_local_seam_graph import residual

from experiments.structure import relative_drift as d
from tests.test_free_boundary_lengths import sample
from tests.test_independent_controls import curved


@pytest.mark.parametrize("example", [sample, curved])
def test_common_envelope(example):
    p, ops = example()
    model = d.form(p, ops)
    a, b = [d.solve(p, ops, model, m, failures(p)) for m in d.METHODS]
    for item in (a, b):
        assert item["status"] == "accepted"
        q = restore(p, item["solution"])
        assert max(residual(q, o) for o in ops) <= 3.0
        assert d.measure(p, q)["peak_um"] <= 30000
    assert a["total_um"] <= b["total_um"] + 1
    assert b["drift_ppm"] <= a["drift_ppm"] + 1


def test_impossible_request():
    p, ops = sample()
    ops[0] = ["gather", *ops[0][1:3], 100.0]
    model = d.form(p, ops)
    for name in d.METHODS:
        assert d.solve(p, ops, model, name, failures(p))["status"] == "infeasible"


def test_controlled_drift_and_budget():
    p, ops = sample()
    q = p.copy()
    q.panels["a"].vertices[0] += [6.0, -3.0]
    assert d.measure(p, q) == {"peak_um": 9000, "total_um": 9000, "drift_ppm": 150000}
    x = d.solve(p, ops, d.form(p, ops), "relative", failures(p))
    with pytest.raises(ValueError, match="allowance"):
        d.inspect(p, ops, {**x["solution"], "radius": 31}, failures(p))
