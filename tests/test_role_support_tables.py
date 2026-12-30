"""Validate S307 denominators and counts across independently produced tables."""

import csv
from pathlib import Path


def records(name):
    with (
        Path(__file__).resolve().parents[1]
        / "reports"
        / ("role_support_" + name + ".csv")
    ).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_balanced_intervention():
    (info,) = records("masks")
    assert int(info["distinct"]) == 91
    assert int(info["disagreements"]) == 1589
    assert int(info["replaced"]) == 314
    assert sum(int(x["total"]) for x in records("switches")) == 1589
    for m in ("S", "R"):
        assert sum(int(x[m]) for x in records("switches")) == 314


def test_same_controls_and_denominators():
    local = {r["method"]: r for r in records("local") if r["group"] == "all"}
    scores = {r["method"]: r for r in records("outcomes")}
    assert set(local) == set(scores) == set("EPSR")
    for m, passed, verified, joint in (("E", 5840, 76, 64), ("P", 5950, 73, 58)):
        assert int(local[m]["pass"]) == passed
        assert int(scores[m]["verified"]) == verified
        assert int(scores[m]["joint"]) == joint
    for m in scores:
        assert int(scores[m]["generation_rejected"]) == 32
        assert int(local[m]["n"]) == 14266
        assert int(local[m]["matched"]) == 7632
    pairs = records("pairs")
    assert len(pairs) == 30
    for r in pairs:
        k = r["metric"]
        table = local if k in ("instruction", "local") else scores
        col = "pass" if k == "local" else k
        diff = int(table["S"][col]) - int(table[r["control"]][col])
        assert int(r["num"]) == diff
        assert int(r["den"]) == (14266 if table is local else 500)
        assert int(r["groups"]) == {"design": 500, "contour": 325}[r["unit"]]
    for m in ("S", "R"):
        causes = [
            r for r in records("causes") if r["method"] == m and r["subset"] == "all"
        ]
        assert (
            sum(int(r["gain"]) - int(r["loss"]) for r in causes)
            == int(local[m]["pass"]) - 5840
        )
        assert sum(int(r["matched"]) for r in causes) == 7632
        for r in causes:
            assert sum(
                int(r[k])
                for k in ("instruction", "mapping", "failure", "fixed_length", "own")
            ) == int(r["loss"])


def test_instruction_replay():
    local = {r["method"]: r for r in records("local") if r["group"] == "all"}
    for r in records("instructions"):
        m = r["method"]
        assert int(r["three"]) == int(local[m]["instruction"])
        assert int(r["exact"]) <= int(r["three"]) <= int(r["side"]) <= int(r["match"])
        assert int(r["full_exact"]) <= int(r["full_rule"]) <= int(r["complete"]) == 126
        assert int(r["full_exact"]) == {"E": 66, "P": 60, "R": 66, "S": 66}[m]


def test_completeness_bound_and_paired_reach():
    rows = records("eligibility")
    assert len(rows) == 24
    for m in "EPSR":
        both = [r for r in rows if r["subset"] == "all" and r["method"] == m]
        assert {int(r["complete"]): int(r["cases"]) for r in both} == {0: 374, 1: 126}
        assert (
            sum(
                int(r["cases"])
                for r in rows
                if r["method"] == m and r["subset"] == "different"
            )
            == 91
        )
        for r in rows:
            if r["complete"] == "0":
                assert int(r["verified"]) == int(r["joint"]) == int(r["full_rule"]) == 0
        for name, metrics in (
            ("instructions", ["n", "match", "exact", "three", "full_rule"]),
            ("outcomes", ["t2", "verified", "joint"]),
        ):
            (y,) = [r for r in records(name) if r["method"] == m]
            for k in metrics:
                assert int(y[k]) == sum(int(r[k]) for r in both)
        (z,) = [r for r in records("local") if r["method"] == m and r["group"] == "all"]
        assert int(z["pass"]) == sum(int(r["local"]) for r in both)
