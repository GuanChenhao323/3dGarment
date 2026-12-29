import pytest
from guard_cut_geometry import failures

from experiments.structure import grade_relative_drift as g
from tests.test_free_boundary_lengths import sample


def test_replay_and_changed_result():
    p, ops = sample()
    s = g.draw.solver
    v = s.solve(p, ops, s.form(p, ops), "relative", failures(p))
    assert g.replay(p, p, ops, v) is not None
    with pytest.raises(ValueError, match="Changed proposal"):
        g.replay(p, p, ops, {**v, "drift_ppm": v["drift_ppm"] + 1})
    assert g.replay(p, p, ops, {"status": "infeasible"}) is None


def test_shared_support_only():
    values = {"peak_um": 23, "drift_ppm": 4, "total_um": 80}
    seq = [
        {"proof": {"move_mode": values, "relative_mode": values}},
        {"proof": {"move_mode": values}},
    ]
    assert [t["n"] for t in g.common(seq, "all", "mode")] == [1, 1]


def test_gate_requires_both_controls_and_fidelity():
    summary = {
        ("all", m, k): {
            "joint": 75,
            "verified": 81,
            "iou_sum": 370000000,
            "f1_sum": 390000000,
            "t1_fail": 65,
        }
        for m in g.METHODS
        for k in g.draw.RULES
    }
    x = summary["all", "relative", "predicted"]
    x["joint"] = 80
    assert g.decision(summary)["advance"] == 1
    summary["all", "relative", "mode"]["joint"] = 76
    assert g.decision(summary)["advance"] == 0
    x["iou_sum"] -= 1000001
    assert g.decision(summary)["fidelity"] == 0
