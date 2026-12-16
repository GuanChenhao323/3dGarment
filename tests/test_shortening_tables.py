import csv
from pathlib import Path


def read(tag):
    path = (
        Path(__file__).resolve().parents[1] / "reports" / ("shortening_" + tag + ".csv")
    )
    with path.open(encoding="ascii", newline="") as f:
        return [
            {k: int(v) if v.lstrip("-").isdigit() else v for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


def test_fixed_cohorts():
    scores = {(r["support"], r["method"]): r for r in read("scores")}
    assert len(scores) == 9
    changes = read("changes")
    assert len(changes) == 36
    for (tag, k), r in scores.items():
        b = scores[tag, "median"]
        for f in ("n", "direct", "pinned", "gathers", "complete", "own", "rejected"):
            assert r[f] == b[f]
        assert r["failed"] == b["failed"] + r["harmed"] - r["fixed"]
        assert r["own"] == 0 and r["severe"] <= r["failed"]
        if k == "median":
            continue
        parts = [x for x in changes if x["support"] == tag and x["method"] == k]
        assert len(parts) == 6
        assert sum(x["before"] for x in parts) == b["failed"]
        for name, col in (
            ("n", "pinned"),
            ("fix", "fixed"),
            ("harm", "harmed"),
            ("after", "failed"),
        ):
            assert sum(x[name] for x in parts) == r[col]
        assert next(x["n"] for x in parts if x["metric"] == "other") == r["direct"]
    pairs = read("pairs")
    assert len(pairs) == 36
    for r in pairs:
        f = r["metric"]
        a = scores[r["support"], r["method"]]
        b = scores[r["support"], r["control"]]
        scale = 1 if f in ("bound_ppm", "error_um") else 10**6
        assert r["n"] == r["higher"] + r["lower"] + r["same"]
        assert r["delta"] == round(scale * (a[f] - b[f]) / r["denominator"])
        assert r["lo"] <= r["delta"] <= r["hi"]


def test_boundary_events():
    counts = {r["metric"]: r for r in read("counts")}
    b = counts["harmed"]
    x = next(
        r
        for r in read("changes")
        if r["support"] == "all"
        and r["metric"] == "modal"
        and r["method"] == "shortening"
    )
    assert counts["all"]["n"] == x["n"] == 118
    assert x["harm"] == b["n"] == 117
    for field in (
        "risk_reduced",
        "median_boundary",
        "boundary_mode",
        "zero_cost",
        "raw_gap",
        "draft_over",
        "final_over",
    ):
        assert b[field] == b["n"]
    assert b["compatible"] == 115
