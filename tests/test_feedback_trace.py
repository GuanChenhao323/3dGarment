"""Regression for a reference with a vertex-specific cut defect."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from experiments.structure import feedback_trace as trace


def test_target_cut_categories():
    row = {"novel": 1, "target": [["a", "spike", 3, None]], "changes": []}
    for arm in trace.check.stats.ARMS:
        row[arm] = {k: [] for k in trace.check.stats.MODES}
    row["supplied"]["neighbor"] = [["a", "spike", 2, None]]
    data = trace.cut_totals([row])
    [r] = [
        v
        for v in data
        if v["arm"] == "supplied"
        and v["base"] == "target"
        and v["model"] == "neighbor"
        and v["check"] == "spike"
    ]
    assert r["same_defect"] == 0 and r["same_panel"] == r["same_design"] == 1
