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


def test_timing_and_stability():
    data = records("joint_timing_scores")
    t = {(r["group"], r["arm"], r["stage"]): r for r in data}
    assert len(t) == len(data) == 44
    previous = {
        r["group"]: r
        for r in records("boundary_geometry_scores")
        if r["arm"] == "joint_aligned"
    }
    for (g, k, s), r in t.items():
        assert 0 <= r["joint"] <= min(r["full_rule"], r["verified"], r["self_pass"])
        assert r["verified"] <= r["strict"] <= min(r["t2"], r["complete"])
        assert (
            r["valid"]
            + sum(
                r[m]
                for m in ("generation_rejected", "solver_failed", "relation_rejected")
            )
            == r["n"]
        )
        if k == "free" and g != "focus":
            assert all(
                previous[g][m] == r[m] for m in previous[g].keys() & r.keys() - {"arm"}
            )
        if s == "raw" and r["valid"] == t[g, k, "final"]["valid"]:
            for m in ("full_rule", "complete"):
                assert r[m] == t[g, k, "final"][m]
    pairs = records("joint_timing_pairs")
    assert len(pairs) == 408
    for r in pairs:
        g, m = r["group"], r["metric"]
        a, b = t[g, r["arm"], "final"], t[g, r["control"], "final"]
        if m in ("iou_ppm", "f1_ppm", "cd_um"):
            expected = (a[m + "_sum"] - b[m + "_sum"]) / a["n"]
            if m == "cd_um":
                expected *= 1e6
        else:
            expected = 1e6 * (a[m] - b[m]) / a["n"]
        assert abs(expected - r["delta"]) <= 1
        if m in (
            "complete",
            "joint",
            "t2",
            "verified",
            "t1_fail",
            "self_pass",
            "full_rule",
        ):
            assert a[m] - b[m] == r["higher"] - r["lower"]
            if (r["arm"], r["control"]) == ("aa", "ma"):
                maps = [v for v in records("joint_timing_maps") if v["group"] == g]
                assert sum(v[m + "_up"] for v in maps) == r["higher"]
                assert sum(v[m + "_down"] for v in maps) == r["lower"]
    (gate,) = records("joint_timing_gate")
    a, b = t["all", "aa", "final"], t["all", "ma", "final"]
    assert gate["five"] == int(a["joint"] >= 5 + b["joint"])
    assert gate["free"] == int(a["joint"] >= t["all", "free", "final"]["joint"])
    assert gate["cuts"] == int(a["t1_fail"] <= b["t1_fail"])
    assert gate["shape"] == int(
        min(a[k] - b[k] for k in ("iou_ppm_sum", "f1_ppm_sum")) >= -1_000_000
    )
    assert gate["novel"] == int(
        t["novel", "aa", "final"]["joint"] >= t["novel", "ma", "final"]["joint"]
    )
    assert gate["advance"] == int(
        all(gate[k] for k in ("five", "free", "cuts", "shape", "novel"))
    )
