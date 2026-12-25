"""Check paired flows, frozen roles and donor swap decisions."""

import csv
from pathlib import Path


def read(name):
    with (Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")).open(
        encoding="ascii"
    ) as f:
        return [
            {
                k: v
                if k
                in (
                    "group",
                    "support",
                    "mode",
                    "bank",
                    "metric",
                    "against",
                    "arm",
                    "control",
                    "priority",
                    "kind",
                    "reader",
                    "map",
                )
                else int(v)
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
        ]


def test_confusions():
    old = {v["group"]: v for v in read("role_transfer_totals")}
    flow = {(v["group"], v["map"]): v for v in read("donor_transition_flows")}
    false = {(v["group"], v["kind"]): v for v in read("donor_transition_false")}
    states = ("miss", "correct", "reverse")
    assert len(flow) == len(false) == 10
    for (g, k), r in flow.items():
        assert r["n"] == sum(r[a + "_" + b] for a in states for b in states)
        assert r["gain"] - r["loss"] == r["ce"] - r["original"]
        assert 0 <= r["gain"] <= min(r["ce"], r["n"] - r["original"])
        if g in old and k == "geometry":
            z = old[g]
            assert r["n"] == z["gathers"]
            for a in ("miss", "reverse"):
                assert z["original_" + a] == sum(r[a + "_" + b] for b in states)
                assert z["ce_" + a] == sum(r[b + "_" + a] for b in states)
            for a in ("original", "ce"):
                assert z[a + "_false"] == sum(
                    false[g, b][a] for b in ("ease", "seam_equal")
                )
            assert (
                sum(false[g, b]["n"] for b in ("ease", "seam_equal")) + r["n"]
                == z["matched"]
            )
    for r in false.values():
        assert r["added"] - r["fixed"] == r["ce"] - r["original"]


def test_crosses():
    paired = {(r["group"], r["arm"]): r for r in read("paired_role_scores")}
    geom = {v["group"]: v for v in read("role_transfer_totals")}
    scores = {(r["group"], r["reader"]): r for r in read("donor_transition_scores")}
    assert len(scores) == 20
    for (g, k), v in scores.items():
        assert 0 <= v["amounts"] <= v["signed"] <= v["n"]
        assert 0 <= v["geometry"] <= v["n"]
        if k not in ("oo", "cc"):
            continue
        arm = "original" if k == "oo" else "ce"
        if (g, arm) in paired:
            p = paired[g, arm]
            assert (v["signed"], v["amounts"]) == (p["sides"], p["amounts"])
        if g in geom:
            assert (
                v["geometry"] == geom[g][arm + "_full"]
                and v["unmatched"] == geom[g]["unmatched"]
            )
    d = {k: r for (g, k), r in scores.items() if g == "all"}
    switch = (
        all(d["co"][k] >= d["cc"][k] + 5 for k in ("geometry", "signed"))
        and d["co"]["amounts"] >= d["cc"]["amounts"]
    )
    interval = read("donor_transition_intervals")
    assert len(interval) == 2
    flows = {v["map"]: v for v in read("donor_transition_flows") if v["group"] == "all"}
    for r in interval:
        z = flows[r["map"]]
        assert (
            r["plans"] == 308
            and r["ppm"] == round(1e6 * (z["ce"] - z["original"]) / z["n"])
            and r["lo"] <= r["hi"]
        )
    a = flows["geometry"]
    (gate,) = read("donor_transition_gate")
    assert gate["miss_net"] == a["miss_reverse"] - a["reverse_miss"]
    assert gate["correct_net"] == a["correct_reverse"] - a["reverse_correct"]
    assert gate["miss_net"] + gate["correct_net"] == 17
    assert gate["expansion"] == int(2 * gate["miss_net"] > 17)
    assert gate["switch"] == int(switch)
    assert gate["worse"] == int(all(r["hi"] < 0 for r in interval))
