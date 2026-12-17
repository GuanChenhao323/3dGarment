"""Check published subgroup arithmetic without reading private sample records."""

import csv
from pathlib import Path


def data(stem):
    with (Path(__file__).resolve().parents[1] / "reports" / (stem + ".csv")).open(
        encoding="ascii"
    ) as f:
        return [
            {k: int(v) if v.isdigit() else v for k, v in row.items()}
            for row in csv.DictReader(f)
        ]


def test_structural_exclusions():
    x = {r["support"]: r for r in data("contour_ambiguity")}
    assert {k: r["n"] for k, r in x.items()} == {
        "exact": 177,
        "miss": 49,
        "other": 128,
        "panel": 45,
        "edge": 1,
        "complete": 3,
    }
    for k in x["exact"]:
        if k == "support" or k.startswith("median_"):
            continue
        assert x["exact"][k] == x["miss"][k] + x["other"][k]
        assert x["miss"][k] == sum(x[s][k] for s in ("panel", "edge", "complete"))
    for r in x.values():
        assert (
            r["target_le_1"]
            <= r["target_le_2"]
            == r["target_close"]
            <= r["target_le_5"]
            <= r["target_le_10"]
            <= r["changed"]
            <= r["n"]
        )
        assert r["ambiguous_escape"] <= min(r["escape"], r["ambiguous"])
        assert r["ambiguous"] <= min(r["target_close"], r["small_signed"])
        assert r["small_signed"] <= r["small_incidence"] <= r["n"]
        assert abs(r["small_signed"] - r["small_fine"]) <= r["resolution_change"]
    assert x["panel"]["changed"] == 45


def test_all_arms_and_registered_conditions():
    x = {(r["support"], r["arm"]): r for r in data("dimension_matches")}
    assert len(x) == 30
    for (group, arm), r in x.items():
        z = x[group, "original"]
        assert r["n"] == z["n"]
        assert z["complete"] + r["gain"] == r["complete"] + r["loss"]
        assert r["loss"] <= z["complete"] <= z["n"] - r["gain"]
        if group == "exact":
            for k in ("complete", "matched", "gain", "loss", "n"):
                assert r[k] == sum(x[t, arm][k] for t in ("miss", "other"))
                assert x["miss", arm][k] == sum(
                    x[t, arm][k] for t in ("panel", "edge", "complete")
                )
    assert x["miss", "original"]["complete"] == 3
    (d,) = data("dimension_decision")
    for arm in ("perimeter", "box"):
        v = x["exact", arm]
        assert d[arm] == int(
            x["panel", arm]["gain"] >= 10
            and v["complete"] >= 5 + x["exact", "original"]["complete"]
            and v["complete"]
            > max(x["exact", m]["complete"] for m in ("rotated", "common"))
        )
    assert d["next"] == (
        "perimeter" if d["perimeter"] else "box" if d["box"] else "length"
    )
    assert d["ambiguity"] == int(
        next(
            z["ambiguous"] for z in data("contour_ambiguity") if z["support"] == "panel"
        )
        >= 23
    )


def test_signed_maps_and_shared_program():
    raw = data("signed_lengths")
    x = {(r["support"], r["arm"]): r for r in raw}
    assert len(raw) == len(x) == 16
    for (s, a), r in x.items():
        for f in (
            "endpoint",
            "initial",
            "finish",
            "family",
            "direction",
            "program",
            "common",
            "seam_equal",
            "ease",
            "gather",
        ):
            assert r[f + "_all"] <= r[f] <= r["n"]
            if s == "exact":
                assert r[f] == x["miss", a][f] + x["other", a][f]
        assert (
            r["common_clean_self"]
            <= r["common"]
            <= r["program"]
            <= r["direction"]
            <= r["family"]
        )
        assert (
            r["common"]
            <= r["finish"]
            <= r["endpoint"]
            <= min(r["seam_equal"], r["ease"], r["gather"])
        )
        if a != "mode":
            assert all(
                r[k] == x[s, "early"][k] for k in ("family", "direction", "program")
            )
        if a == "free":
            assert r["initial"] == r["finish"] and r["official_joint"] == "na"
        else:
            assert r["official_joint"] <= r["official_verified"] <= r["n"]
    assert x["miss", "free"]["endpoint"] <= 11
    diff = data("signed_pairs")
    assert len(diff) == 60
    for r in diff:
        s, k, f = r["support"], r["against"], r["metric"]
        b = x[s, k][f]
        assert b + r["gain"] == x[s, "early"][f] + r["loss"]
        assert r["loss"] <= b <= x[s, k]["n"] - r["gain"]
    z = x["miss", "early"]
    (d,) = data("signed_decision")
    assert [d[k] for k in ("family", "direction", "amount", "geometry", "common")] == [
        49 - z["family"],
        z["family"] - z["direction"],
        z["direction"] - z["program"],
        z["program"] - z["common"],
        z["common"],
    ]
    if z["program"] <= 24:
        assert d["next"] == max(("family", "direction", "amount"), key=d.get)
    else:
        assert d["next"] == ("geometry" if d["geometry"] >= 10 else "rematch")
