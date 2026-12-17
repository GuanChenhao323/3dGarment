"""Reconcile the public CSVs without the private drawings or the training environment."""

import csv
from pathlib import Path


def table(key, *index):
    path = Path(__file__).resolve().parents[1] / "reports" / f"covariance_{key}.csv"
    with path.open(encoding="ascii", newline="") as f:
        rows = list(csv.DictReader(f))
    idx = {
        tuple(x[k] for k in index): {k: int(v) for k, v in x.items() if k not in index}
        for x in rows
    }
    assert len(idx) == len(rows)
    return idx


def test_denominators_and_contrasts():
    scores = table("scores", "support", "arm")
    effects = table("effects", "support", "vs", "metric")
    pairs = table("pairs", "support", "vs", "metric")
    assert (len(scores), len(effects), len(pairs)) == (18, 90, 180)
    for (tag, _), r in scores.items():
        assert (
            r["valid"] + r["rejected"]
            == r["n"]
            == {"all": 500, "unseen": 111, "novel": 42}[tag]
        )
        assert r["matched"] + r["missing"] == r["target"]
        assert r["matched"] + r["unmatched"] == r["predicted"]
        assert r["clean"] <= r["safe"] <= r["complete"] <= r["valid"]
        assert r["safe"] <= r["valid"] - r["cut_fail"]
        assert r["complete"] - r["safe"] <= r["cut_fail"]
        if tag == "all":
            assert r["target"] == 14266
    for (tag, k, m), p in pairs.items():
        a, b = scores[tag, k], scores[tag, "full"]
        assert a["n"] == b["n"] == p["n"]
        assert p["higher"] + p["lower"] <= p["n"]
        if m == "motion_um":
            continue
        metric = m + "_sum" if m.endswith("_ppm") else m
        assert b[metric] - a[metric] == p["sum_diff"]
    for key, e in effects.items():
        p = pairs[key]
        assert all(e[t] == p[t] for t in ("n", "higher", "lower"))
        assert e["positive"] + e["negative"] <= e["groups"] <= e["n"]
        if key[0] == "all":
            assert e["groups"] == 325
        scale = 1 if key[-1].endswith("_ppm") else 1000000
        assert abs(e["delta_ppm"] - p["sum_diff"] * scale / p["n"]) <= 0.500001
        for prefix in ("", "group_"):
            assert e[prefix + "lo_ppm"] <= e[prefix + "hi_ppm"]


def test_stitch_and_design_accounting():
    scores = table("scores", "support", "arm")
    flow = table("addresses", "support", "vs")
    parts = table("support", "support")
    pairs = table("pairs", "support", "vs", "metric")
    assert len(flow) == 15 and len(parts) == 3
    assert parts["all",]["pairs"] == 13992
    for (tag, k), t in flow.items():
        part = parts[tag,]
        assert part["affected"] <= part["n"] == t["n"]
        assert part["affected"] <= part["sparse"] <= part["panels"]
        assert (
            sum(t[x] for x in ("stable", "changed", "lost", "new", "absent"))
            == part["pairs"]
        )
        assert (
            sum(t[x] for x in ("still_good", "corrected", "introduced", "still_bad"))
            == t["stable"]
        )
        for arm, addr, flag in (
            (k, "lost", "corrected"),
            ("full", "new", "introduced"),
        ):
            r = scores[tag, arm]
            assert r["matched"] == t["stable"] + t["changed"] + t[addr]
            assert 0 <= r["over"] - t["still_bad"] - t[flag] <= t["changed"] + t[addr]
        for direction, label in (("higher", "gain_"), ("lower", "loss_")):
            assert pairs[tag, k, "clean"][direction] == sum(
                v for key, v in t.items() if key.startswith(label)
            )


def test_registered_gate():
    s = table("scores", "support", "arm")
    p = table("pairs", "support", "vs", "metric")
    a, b = s["all", "full"], s["all", "no_ease"]
    flags = {
        "safe": a["safe"] > b["safe"],
        "controls": a["safe"]
        >= max(s["all", k]["safe"] for k in ("isotropic", "diagonal")),
        "clean": a["clean"] >= b["clean"],
        "unseen_gain": p["unseen", "no_ease", "safe"]["higher"] > 0,
    }
    for k in ("iou_ppm", "f1_ppm"):
        flags[k] = a[k + "_sum"] + 1000000 >= b[k + "_sum"]
    assert table("gate")[()] == {**flags, "advance": all(flags.values())}


def test_stable_violations_by_construction_target():
    t = table("lengths", "reference", "typed", "construction")
    a = table("addresses", "support", "vs")["all", "no_ease"]
    for k in ("stable", "corrected", "introduced"):
        assert sum(v[k] for v in t.values()) == a[k]
    for (ref, _, fit), v in t.items():
        assert all(isinstance(n, int) for n in v.values())
        assert v["to4"] + v["to6"] + v["above6"] == v["introduced"]
        assert v["in_loss"] <= v["introduced"]
        if ref == "seam_equal" and fit == "same":
            assert v["fit_failed"] == v["approx_over"] == v["introduced"]
            assert v["discrepancy_over_100um"] == 0
            assert v["normalized_over"] <= v["introduced"]


def test_selected_replay_counts():
    data = table("replay", "arm")
    n = table("addresses", "support", "vs")["all", "no_ease"]["loss_length"]
    assert len(data) == 4 and n == 14
    for (arm,), z in data.items():
        assert z["n"] == n and z["cut"] == z["invalid"] == 0
        assert z["over"] == data["w1_n4",]["over"] - z["gained"] + z["lost"]
        assert z["clean"] == (n if arm.startswith("w16_") else 0)
        assert z["steps"] <= n * int(arm.split("_n")[1])
