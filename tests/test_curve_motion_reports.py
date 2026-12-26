import csv
from pathlib import Path


def read(name):
    with (Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")).open(
        encoding="ascii"
    ) as f:
        return [
            {
                k: v
                if k in ("group", "method", "rule", "arm", "policy", "metric")
                else int(v)
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
        ]


def test_reuse():
    d = {(r["group"], r["method"], r["rule"]): r for r in read("curve_motion_scores")}
    assert len(d) == 27
    old = {
        (r["group"], r["policy"]): r
        for r in read("height_drawing_scores")
        if r["arm"] == "height"
    }
    attempts = {
        (r["group"], r["method"], r["rule"]): r for r in read("curve_motion_trials")
    }
    assert len(attempts) == 18
    for (g, m, k), r in d.items():
        z = old[g, k]
        assert 0 <= r["joint"] <= min(r["self_pass"], r["verified"], r["full_rule"])
        assert r["peak_um"] <= 10000 and r["t1_fail"] <= z["t1_fail"]
        assert z["full_rule"] == r["full_rule"] and z["complete"] == r["complete"]
        assert r["over"] == old[g, "raw"]["over"] - r["fixed"] + r["harmed"]
        if m == "archive":
            assert all(v == z[j] for j, v in r.items() if j in z)
            continue
        a = attempts[g, m, k]
        assert a["satisfied"] == z["self_pass"]
        assert a["control_peak_um"] <= 10000
        assert a["accepted"] + a["satisfied"] == r["self_pass"]
        assert (
            r["n"]
            == a["tried"] + a["satisfied"] + a["blocked"] + a["missing"] + a["failed"]
        )
        assert a["tried"] == sum(
            a[j]
            for j in (
                "accepted",
                "iterations",
                "unknown",
                "stationary",
                "cut",
                "degenerate",
            )
        )
        assert a["tried"] == attempts[g, "turn", k]["tried"]
        assert z["joint"] <= r["joint"] <= z["joint"] + a["accepted"]


def test_effects():
    d = {(r["group"], r["method"], r["rule"]): r for r in read("curve_motion_scores")}
    pairs = read("curve_motion_pairs")
    assert len(pairs) == 96
    for r in pairs:
        g, m, k = r["group"], r["method"], r["rule"]
        a, b = d[g, "flex", "predicted"], d[g, m, k]
        metric = r["metric"]
        assert r["higher"] + r["lower"] <= a["n"] and r["lo"] <= r["hi"]
        if metric.endswith("_ppm"):
            key = metric[:-3] + "sum"
            assert abs((a[key] - b[key]) / a["n"] - r["delta"]) <= 0.501
        else:
            assert r["higher"] - r["lower"] == a[metric] - b[metric]
            assert r["delta"] == round(1e6 * (a[metric] - b[metric]) / a["n"])
    x, y, z = (d["all", m, "predicted"] for m in ("flex", "turn", "archive"))
    flags = {
        "joint": int(x["joint"] >= max(y["joint"], z["joint"]) + 5),
        "verified": int(x["verified"] >= z["verified"]),
        "cuts": int(x["t1_fail"] <= z["t1_fail"]),
        "fidelity": int(all(z[k] - x[k] <= 1000000 for k in ("iou_sum", "f1_sum"))),
    }
    assert read("curve_motion_gate") == [{**flags, "advance": int(all(flags.values()))}]
