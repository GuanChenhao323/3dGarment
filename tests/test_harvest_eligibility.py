import csv
from pathlib import Path

import pytest
from audit_harvest_eligibility import flags


def test_non_seam_exclusion_stays_separate():
    r = {
        "tol_mm": 0.5,
        "structurally_valid": True,
        "n_stitches": 1,
        "all_pass": False,
        "by_type": {"gather": {"fail": 0}, "dimension": {"fail": 1}},
    }
    v = flags(r)
    assert v["eligible"] == v["seam_fail"] == 0
    assert v["other_fail"] == v["gather"] == 1
    for k, x in (("tol_mm", 3), ("all_pass", True), ("structurally_valid", False)):
        with pytest.raises(ValueError):
            flags({**r, k: x})


def test_full_validation_counts_with_all_rejections():
    with Path("reports/paired8_eligibility.csv").open() as f:
        rows = [
            {k: int(v) for k, v in r.items() if k != "support"}
            for r in csv.DictReader(f)
        ]
    total, passed, failed = rows
    assert total == {k: passed[k] + failed[k] for k in passed}
    assert passed["eligible"] == passed["n"] and not failed["eligible"]
    assert (
        total["n"],
        total["raw"],
        total["program"],
        total["raw_gain"],
        total["raw_loss"],
    ) == (500, 80, 108, 37, 9)
    assert (
        total["stitches"] == 14266
        and total["raw_reject"] == 26
        and total["program_reject"] == 32
    )
    for v in rows:
        for k in ("raw", "equal", "lookup", "lookup_verified"):
            t = "program_verified" if k == "lookup_verified" else "program"
            assert v[t] - v[k] == v[k + "_gain"] - v[k + "_loss"]
            assert 0 <= v[k + "_gain"] <= min(v[t], v["n"] - v[k])
    with Path("reports/paired8_lookup_scores.csv").open() as f:
        control = {v["method"]: v for v in csv.DictReader(f)}
    for k, name in (
        ("equal", "geometry_equal"),
        ("lookup", "geometry_procedure"),
        ("program", "program_emitted"),
    ):
        assert total[k] == int(control[name]["t2"])
        if k != "equal":
            assert total[k + "_verified"] == int(control[name]["verified"])
