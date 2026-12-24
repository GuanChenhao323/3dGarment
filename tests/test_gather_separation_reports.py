"""Reconcile the public lookup and amount diagnostics to the frozen comparisons."""

import csv
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / "reports"


def read(name):
    with (BASE / f"{name}.csv").open(encoding="ascii") as f:
        return list(csv.DictReader(f))


def numeric(r):
    return {k: int(v) for k, v in r.items() if v.lstrip("-").isdigit()}


def test_lookup_discordance():
    baseline = {
        (r["group"], r["mm"]): numeric(r)
        for r in read("localized_closure_pairs")
        if r["control"] == "equal" and r["test"] == "over"
    }
    rows = read("closure_lookup_location")
    assert len(rows) == 24
    gate = []
    for r in rows:
        x = numeric(r)
        v = baseline[r["group"], r["mm"]]
        assert x["predicted_wins"] == v["gain"] and x["predicted_losses"] == v["loss"]
        assert x["predicted"] - x["equal"] == v["gain"] - v["loss"]
        assert x["gain"] == v["gain"] - x["reproduced"] + x["lost_common"]
        assert x["loss"] == x["extra"] + x["restored"]
        assert x["gain"] - x["loss"] == x["predicted"] - x["control_pass"]
        assert x["same"] + x["gain"] + x["loss"] <= x["n"]
        assert x["orders"] == v["orders"]
        assert x["delta_ppm"] == round(1e6 * (x["gain"] - x["loss"]) / x["n"])
        if r["group"] == "all" and r["mm"] == "20":
            gate.append(x["gain"] > x["loss"] and x["cluster_lo"] > 0)
    assert len(gate) == 2 and int(all(gate)) == int(
        read("closure_lookup_location_gate")[0]["advance"]
    )


def test_reference_groups():
    counts = {r["group"]: numeric(r) for r in read("gather_separation_counts")}
    assert len(counts) == 5
    for key, val in counts["all"].items():
        assert val == sum(r[key] for g, r in counts.items() if g != "all")
    for r in read("gather_separation_flow"):
        z = numeric(r)
        x = counts[r["group"]]
        assert z["n"] == x["n"] == sum(v for k, v in z.items() if k != "n")
        assert x["n"] >= x["order"] >= x["located"] >= x["predicted"] >= z["pass_all"]
        assert x["order"] >= x["sites"] >= x["sides"] >= x["amounts"] >= z["pass_all"]
        assert x["gain"] >= x["exclude_fixed"] >= x["win_correct_excludes_fixed"]
        assert x["gain"] >= x["win_gathers_correct"] >= x["win_correct_excludes_fixed"]
        if r["group"] == "separated":
            gate = numeric(read("gather_separation_gate")[0])
            assert gate["before"] == z["n"] - x["located"]
            assert (
                gate["command"] == z["sites_lost"] + z["sides_lost"] + z["amounts_lost"]
            )
            assert gate["geometry_first"] == int(gate["before"] > gate["command"])


def test_endpoints():
    rows = read("gather_separation_overlap")
    assert len(rows) == 45
    all_ = [numeric(r) for r in rows if r["group"] == "all"]
    for k, gain, loss in (("screen_delta", 23, 1), ("neutral_delta", 22, 1)):
        assert sum(x["n"] for x in all_) == 500
        assert sum(x["n"] for x in all_ if x[k] == 1) == gain
        assert sum(x["n"] for x in all_ if x[k] == -1) == loss
    by = {
        (r["grouping"], r["endpoint"]): numeric(r)
        for r in read("gather_separation_groups")
    }
    old = next(
        r
        for r in read("route_clusters")
        if r["a"] == "late" and r["b"] == "equal10" and r["metric"] == "signed_verified"
    )
    assert by["contour", "neutral"] == numeric(old)
    screen = by["order_key", "screen"]
    orig = next(
        numeric(r)
        for r in read("localized_closure_pairs")
        if r["control"] == "equal"
        and r["group"] == "all"
        and r["mm"] == "20"
        and r["test"] == "over"
    )
    for k in ("lo", "hi"):
        assert screen[k + "_ppm"] == orig["cluster_" + k]
    for (key, endpoint), x in by.items():
        net = 22 if endpoint == "screen" else 21
        assert x["groups"] == (325 if key == "contour" else 262)
        assert x["delta_ppm"] == 2000 * net
        assert x["leave_min"] == net - x["max_gain"]


def test_identity_of_exception():
    data = [numeric(x) for x in read("gather_win_identity")]
    assert len(data) == 8
    assert (
        len({(x["excludes_fixed"], x["fixed_pass"], x["local_pass"]) for x in data})
        == 8
    )
    assert sum(x["wins"] for x in data) == 23
    assert sum(x["also_neutral_win"] for x in data) == 19
    assert all(0 <= x["also_neutral_win"] <= x["wins"] for x in data)
    assert sum(x["wins"] for x in data if x["excludes_fixed"]) == 1
    for x in data:
        if x["wins"]:
            assert x["fixed_pass"] == x["local_pass"] == 1 - x["excludes_fixed"]
