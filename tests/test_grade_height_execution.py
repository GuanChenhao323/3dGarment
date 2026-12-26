import pytest

from experiments.structure import grade_height_execution as m


def test_gate_checks_unrounded_fidelity_and_both_intervals():
    t = {
        ("all", k): {
            "n": 500,
            "joint": 70,
            "verified": 85,
            "t1_fail": 4,
            "iou_sum": 370000000,
            "f1_sum": 380000000,
        }
        for k in m.ARMS
    }
    a = t["all", "height"]
    a.update(joint=74, iou_sum=369000000)
    d = {"group": "all", "control": "mode", "metric": "joint", "lo": 20, "graph_lo": 1}
    assert m.decision(t, [d])["replace"] == 1
    a["iou_sum"] -= 1
    assert m.decision(t, [d])["replace"] == 0
    a["iou_sum"] += 1
    d["graph_lo"] = 0
    assert m.decision(t, [d])["replace"] == 0


def test_cache_key_includes_rules_and_solution():
    u = m.identify({"a": [0], "b": [1], "c": [0]}, {"a": 1, "b": 1, "c": 2})
    assert len(set(u.values())) == 3
    with pytest.raises(ValueError):
        m.identify({"a": [0]}, {})
