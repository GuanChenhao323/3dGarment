"""Test the ordered first failure analysis."""

import pytest

from experiments.structure import joint_attrition as f


def test_first_failure_and_nesting():
    for i, k in enumerate((*f.STAGES, "pass")):
        assert f.failures({v: int(j < i) for j, v in enumerate(f.STAGES)}) == k
    with pytest.raises(ValueError, match="nested"):
        f.failures({**dict.fromkeys(f.STAGES, 1), "graph": 0})


def test_intersection():
    rows = [
        {
            "family": "contour",
            "demand": "none",
            "failure": {"original": "count", "ce": "pass"},
        }
    ]
    for r in f.tables(rows)["joint_attrition.csv"]:
        hit = r["family"] in ("contour", "all") and r["demand"] in ("none", "all")
        assert r["n"] == int(hit)
        assert r["count"] == int(hit and r["reader"] == "original")
        assert r["pass"] == int(hit and r["reader"] == "ce")
