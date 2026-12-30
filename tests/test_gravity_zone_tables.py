"""Validate denominators, paired changes and identity of the two groupings."""

import csv
from pathlib import Path


def rows(name):
    with (
        Path(__file__).resolve().parents[1] / "reports" / ("gravity_" + name + ".csv")
    ).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_all_designs_and_stage_counts():
    records = rows("zones")
    assert len(records) == 8
    for r in records:
        assert int(r["n"]) == 7 and int(r["initial"]) == 2
        assert int(r["comparable"]) + int(r["failed"]) == 5
        assert (
            0
            <= int(r["closed"])
            <= int(r["quality"])
            <= int(r["primary"])
            <= min(int(r[k]) for k in ("retained", "clear", "converged", "comparable"))
        )
        assert int(r["retained"]) + int(r["fallen"]) <= int(r["comparable"])
        if r["method"] == "final":
            assert int(r["clear"]) == int(r["comparable"])
        else:
            assert int(r["primary"]) == 0
    for method in ("base", "final"):
        group = {r["group"]: r for r in records if r["method"] == method}
        for k in set(records[0]) - {"method", "group"}:
            assert int(group["emitted"][k]) + int(group["procedure"][k]) == int(
                group["verified"][k]
            ) + int(group["unverified"][k])


def test_paired_endpoints():
    scores = {(r["group"], r["method"]): r for r in rows("zones")}
    pairs = rows("pairs")
    assert len(pairs) == 32
    for r in pairs:
        k = r["metric"]
        old, new = [scores[r["group"], m] for m in ("base", "final")]
        assert (
            sum(
                int(r[n])
                for n in ("both", "neither", "original_only", "rigid_only", "excluded")
            )
            == int(r["cases"])
            == 7
        )
        assert int(r["excluded"]) == int(new["initial"]) + int(new["failed"])
        assert int(old[k]) == int(r["both"]) + int(r["original_only"])
        assert int(new[k]) == int(r["both"]) + int(r["rigid_only"])


def test_paired_metric_denominators():
    visible = {
        r["group"]: int(r["comparable"])
        for r in rows("zones")
        if r["method"] == "final"
    }
    changes = rows("changes")
    assert len(changes) == 16
    for r in changes:
        assert int(r["scale"]) == (1000000 if r["metric"] == "strain" else 1000)
        assert int(r["n"]) == visible[r["group"]]
        assert int(r["decrease"]) + int(r["increase"]) <= int(r["n"])
