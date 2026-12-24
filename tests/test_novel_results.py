"""Check paired denominators and transfer the structural grades across interventions."""

import csv
from pathlib import Path


def rows(name):
    with (Path("reports") / f"{name}.csv").open(encoding="ascii") as f:
        return [
            {k: int(x) if x.lstrip("-").isdigit() else x for k, x in row.items()}
            for row in csv.DictReader(f)
        ]


def test_novel_exposure():
    counts = {r["group"]: r for r in rows("novel_counts")}
    assert counts["all"]["n"] == 42 and counts["miss"]["outside"] == 20
    for v in counts.values():
        assert v["four"] + v["port"] - v["shared"] == v["either"]
        assert v["outside"] + v["either"] == v["local_full"] == v["n"]
    for r in rows("novel_counts_pairs"):
        v = counts[r["group"]]
        assert sum(r[f"n{i}{j}"] for i in range(2) for j in range(2)) == v["n"]
        assert r["n11"] + r["n10"] == v[r["left"]]
        assert r["n11"] + r["n01"] == v[r["right"]]


def test_drawing_transfers():
    counts = {r["group"]: r for r in rows("novel_counts")}
    checks = {(r["group"], r["arm"]): r for r in rows("novel_drawings")}
    assert len(checks) == 18
    for (group, arm), r in checks.items():
        if group in counts:
            for k in ("incidence", "oriented", "exact"):
                assert r[k] == counts[group][arm + "_" + k]
        assert r["n"] == sum(v for k, v in r.items() if k.startswith("stage_"))
        assert (
            r["n"]
            >= r["oriented"]
            >= r["signed"]
            >= r["signed_verified"]
            >= r["signed_joint"]
        )
        assert r["complete"] >= r["verified"] >= r["joint"] >= r["signed_joint"]
        assert r["complete"] == r["stage_complete"]
    for row in rows("novel_drawings_pairs"):
        a, b = [checks[row["group"], row[k]] for k in ("before", "after")]
        m = row["metric"]
        assert a["n"] == row["n"] == b["n"]
        assert b[m] - a[m] == row["gain"] - row["loss"]


def test_common_map_bounds():
    counts = {r["arm"]: r for r in rows("novel_drawings") if r["group"] == "all"}
    scores = {(r["group"], r["arm"]): r for r in rows("novel_closure")}
    assert scores["all", "predicted"]["eligible"] == counts["profile"]["oriented"]
    assert scores["exact", "predicted"]["eligible"] == counts["profile"]["exact"]
    for (g, a), z in scores.items():
        assert 0 <= z["excluded"] <= z["over"] <= z["seams"]
        if g == "all":
            for k in (
                "seams",
                "eligible",
                "excluded",
                "over",
                "cut",
                "rejected",
                "no_exclusions",
            ):
                assert z[k] == scores["exact", a][k] + scores["other", a][k]
    for r in rows("novel_closure_pairs"):
        p = scores[r["group"], "predicted"]
        v = scores[r["group"], r["control"]]
        k = r["metric"]
        assert (
            p["eligible"]
            == v["eligible"]
            == r["win"] + r["loss"] + r["tie"] + r["sensitive"]
        )
        assert r["low"] <= v[k] - p[k] <= r["high"]
