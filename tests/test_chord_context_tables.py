import csv
from pathlib import Path


def records(name):
    with (
        Path(__file__)
        .resolve()
        .parents[1]
        .joinpath("reports", name + ".csv")
        .open(encoding="utf8") as f
    ):
        return [
            {k: int(v) if v.lstrip("-").isdigit() else v for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


def test_exposure_partitions():
    rows = records("chord_location")
    (full,) = [r for r in rows if r["axis"] == "all"]
    assert full["garments"] == 139 and full["ports"] == 7444
    assert (full["teacher_um"], full["exposed_um"]) == (31587, 33453)
    for axis in ("kind", "phase", "address", "quartile"):
        parts = [r for r in rows if r["axis"] == axis]
        for k in ("ports", "panels"):
            assert sum(r[k] for r in parts) == full[k]
        assert abs(sum(r["increase_um"] for r in parts) - full["increase_um"]) <= len(
            parts
        )
        for k in ("teacher_um", "exposed_um", "gap_um", "move_um"):
            assert abs(sum(r[k] * r["ports"] for r in parts) / 7444 - full[k]) <= 1
    for r in rows:
        assert abs(r["exposed_um"] - r["teacher_um"] - r["gap_um"]) <= 1
        assert abs(r["gap_um"]) <= r["move_um"]
        assert r["positive"] + r["negative"] <= r["garments"]
    (gate,) = records("chord_context_gate")
    for r in rows:
        if r["axis"] == "kind":
            assert gate[r["group"]] == int(
                3 * r["increase_um"] >= 2 * full["increase_um"]
                and r["gap_um"] > 1000
                and 2 * r["positive"] > r["garments"]
            )
        if r["group"] == "first":
            assert r["panels"] == r["garments"] == 139
        if r["group"] == "before":
            assert r["garments"] + gate["first_panel"] == 139
