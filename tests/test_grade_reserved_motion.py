"""Check equal budgets, accounting and the prespecified decision boundary."""

import numpy as np
import pytest
from grade_reserved_motion import candidate
from guard_cut_geometry import failures
from reserve_motion import predict
from run_free_boundary import attempt
from summarize_reserved_motion import contrasts, decision, gate

from sewable.core.geometry import Line
from sewable.core.pattern import Panel, Pattern, Stitch


def test_witness_limits():
    parts = {}
    for k, w in (("p", 100.0), ("q", 180.0)):
        v = np.array([[0.0, 0.0], [w, 0.0], [w, 100.0], [0.0, 100.0]])
        ends = [(i, (i + 1) % 4) for i in range(4)]
        parts[k] = Panel(k, v, ends, [Line(v[i], v[j]) for i, j in ends])
    p = Pattern("x", parts, [Stitch(("p", 0), ("q", 0))])
    ops = [["seam_equal", ("p", 0), ("q", 0)]]
    issues = failures(p)
    rec = predict(p, ops, attempt(p, ops, True, False), issues)
    for branch in ("direct", "staged"):
        _, stats = candidate(p, rec, branch, ops, issues)
        if branch == "staged":
            assert stats["early_um"] <= 20000 and stats["late_um"] <= 10000
        else:
            assert stats["early_um"] == 0 and stats["late_um"] <= 30000
    rec["pressure"]["p"] += 0.5
    with pytest.raises(ValueError):
        candidate(p, rec, "staged", ops, issues)


def test_gate():
    a = {"self_pass": 0, "peak_um": 10000}
    z = {"self_pass": 1, "peak_um": 30000}
    row = {
        "status": {"m": {"staged": "accepted"}},
        "scores": {"m": {"staged": z, "original": a}},
    }
    assert gate([row], "m", "staged")["accepted"] == 1
    row["status"]["m"]["staged"] = "safety"
    with pytest.raises(ValueError):
        gate([row], "m", "staged")
    z.update(a)
    assert gate([row], "m", "staged")["safety"] == 1


def test_group_threshold_and_equal_budget():
    assert len(set(contrasts())) == 33
    a = {
        "method": "program",
        "schedule": "staged",
        "support": "all",
        "n": 500,
        "iou_sum": 100000000,
        "f1_sum": 100000000,
        "verified": 80,
    }
    b = {**a, "schedule": "direct", "f1_sum": 102500000}
    comp = {
        "method": "program",
        "schedule": "staged",
        "control": "program",
        "baseline": "direct",
        "metric": "joint",
        "group_lo": 0,
    }
    assert not decision([a, b], [comp])["advance"]
    comp["group_lo"] = 1
    assert decision([a, b], [comp])["advance"]
    b["f1_sum"] += 1
    assert not decision([a, b], [comp])["advance"]
