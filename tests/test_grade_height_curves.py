import pytest

from experiments.structure import grade_height_curves as study
from tests.test_free_boundary_lengths import sample


def test_replay():
    p, ops = sample()
    result = study.draw.solver.candidate(p, ops, True, study.judge.failures(p))
    q, peak = study.replay(p, p, ops, result, True)
    assert q and 0 < peak <= 10000
    result["steps"][-1]["error"] += 1
    with pytest.raises(ValueError, match="nonlinear"):
        study.replay(p, p, ops, result, True)


def test_limits():
    s = {
        ("all", m, "predicted"): {
            "joint": 10,
            "verified": 20,
            "t1_fail": 5,
            "iou_sum": 400000000,
            "f1_sum": 401000000,
        }
        for m in study.METHODS
    }
    a = s["all", "flex", "predicted"]
    a["joint"] = 15
    assert study.decision(s)["advance"]
    a["iou_sum"] -= 1000001
    assert not study.decision(s)["advance"]
