import csv
from pathlib import Path


def rows(name):
    with (Path("reports") / f"{name}.csv").open(encoding="ascii") as f:
        return [
            {k: int(x) if x.lstrip("-").isdigit() else x for k, x in row.items()}
            for row in csv.DictReader(f)
        ]


def test_locations_reproduce_family_contrasts():
    data = {
        (r["group"], r["family"], r["location"]): r for r in rows("gather_locations")
    }
    assert len(data) == 60
    for r in rows("image_closure_families"):
        g, k = r["group"], r["family"]
        if g not in ("all", "unseen", "novel") or r["metric"] != "excluded":
            continue
        v = data[g, k, "all"]
        assert v["harm_low"] == -r["high"] and v["harm_high"] == -r["low"]
        assert v["seams_low"] == v["seams_high"] == r["seams"]
    for (g, k, l), v in data.items():
        for f in ("new", "rescued", "harm", "seams"):
            assert v[f + "_low"] <= v[f + "_high"]
            if l == "all":
                assert (
                    sum(data[g, k, a][f + "_low"] for a in ("direct", "indirect"))
                    <= v[f + "_low"]
                )
                assert (
                    sum(data[g, k, a][f + "_high"] for a in ("direct", "indirect"))
                    >= v[f + "_high"]
                )
    assert (
        data["all", "non_gather", "direct"]["new_low"]
        > data["all", "non_gather", "indirect"]["new_high"]
    )


def test_cluster_report():
    by = {(r["key"], r["effect"]): r for r in rows("image_closure_clusters")}
    assert len(by) == 24
    for key, n in (("exact", 325), ("runs", 267)):
        z = by[key, "excluded_low"]
        assert z["groups"] == n and z["leave_min"] == 151
        assert (
            z["delta_ppm"] == 350000 and by[key, "excluded_high"]["delta_ppm"] == 478000
        )
        assert by[key, "unblocked"]["delta_ppm"] == 60000
        assert by[key, "over_low"]["lo_ppm"] < 0 < by[key, "over_high"]["hi_ppm"]
