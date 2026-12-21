import pytest

from experiments.structure import grade_condition_vertices as g


def test_gate_requires_control_wins_and_fidelity():
    rows = {
        k: {
            "method": k,
            "support": "all",
            "joint": 84,
            "n": 500,
            "t1_fail": 0,
            "iou_ppm": 400000000,
            "f1_ppm": 380000000,
        }
        for k in g.METHODS
    }
    rows["PP"]["joint"] = 89
    assert g.decision(rows.values())["primary"]
    rows["MP"]["joint"] = 89
    assert not g.decision(rows.values())["primary"]
    rows["JJ"]["joint"] = 90
    assert g.decision(rows.values())["joint_advantage"]
    rows["JJ"]["iou_ppm"] -= 1000001
    assert not g.decision(rows.values())["joint_advantage"]


def test_net_vertex_limit_and_guard():
    baseline = {"self_pass": 0, "joint": 0}
    score = {"joint": 1, "complete": 1, "full_rule": 1}
    assert g.outcomes(score, "ok", 15, 10.0, baseline)["within"] == 1
    assert not g.outcomes(score, "ok", 15, 10.001, baseline)["within"]
    with pytest.raises(ValueError):
        g.outcomes(score, "ok", 0, 8, {"self_pass": 1})
