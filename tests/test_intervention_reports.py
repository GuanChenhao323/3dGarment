"""Check intervention arithmetic separately from the server projection code."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "reports"


def data(name):
    with (ROOT / (name + ".csv")).open(encoding="ascii") as f:
        return [
            {
                k: v
                if k in ("group", "category", "metric", "focus", "policy", "arm")
                else int(v)
                for k, v in row.items()
            }
            for row in csv.DictReader(f)
        ]


def reconcile(arm, history, method):
    name = arm + "_intervention_"
    scores = data(name + "scores")
    cases = data(name + "cases")
    pairs = data(name + "pairs")
    assert (len(scores), len(cases), len(pairs)) == (21, 15, 27)
    for g, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        t = {x["policy"]: x for x in scores if x["group"] == g}
        c = {x["category"]: x for x in cases if x["group"] == g}
        p = {x["metric"]: x for x in pairs if x["group"] == g}
        assert (len(t), len(c), len(p)) == (7, 5, 9)
        a = t["original"]
        assert (
            sum(x["n"] for x in c.values()) == n == c["incomplete"]["n"] + a["complete"]
        )
        assert a["full_rule"] == c["correct"]["n"]
        assert t["role"]["full_rule"] == a["full_rule"] + c["role"]["n"]
        assert t["amount"]["full_rule"] == a["full_rule"] + c["amount"]["n"]
        assert a["verified"] == t["attach"]["joint"]
        for b in ("attach", "exact", "both"):
            assert t[b]["full_rule"] == a["complete"]
        for k, x in t.items():
            assert (
                n
                == x["n"]
                == sum(
                    x[z]
                    for z in (
                        "valid",
                        "generation_rejected",
                        "solver_failed",
                        "relation_rejected",
                    )
                )
            )
            assert x["peak_um"] <= 10000 and x["joint"] <= min(
                x["verified"], x["full_rule"], x["self_pass"]
            )
            if k != "raw":
                assert sum(v[k] for v in c.values()) == x["joint"]
            if k in ("original", "raw"):
                (old,) = [
                    r
                    for r in data(history)
                    if r["arm"] == arm
                    and r["group"] == g
                    and r["policy"] == ("raw" if k == "raw" else method)
                ]
                assert all(
                    v == old[j] for j, v in x.items() if j in old and j != "policy"
                )
        for metric, x in p.items():
            if metric == "interaction":
                net = (
                    t["both"]["joint"]
                    - t["role"]["joint"]
                    - t["amount"]["joint"]
                    + a["joint"]
                )
            else:
                left, right = metric.split("_")
                net = t[left]["joint"] - t[right]["joint"]
                assert net == x["higher"] - x["lower"]
            assert (
                net == x["net"]
                and round(1e6 * net / n) == x["delta"]
                and x["lo"] <= x["hi"]
            )
        if g == "all":
            (gate,) = data(name + "gate")
            assert gate["cut"] == int(t["exact"]["t1_fail"] <= t["raw"]["t1_fail"])
            assert gate["fidelity"] == int(
                all(
                    t["raw"][j] - t["exact"][j] <= n * 2000
                    for j in ("iou_sum", "f1_sum")
                )
            )
            assert gate["benefit"] == int(p["exact_original"]["lo"] > 0)
            assert gate["role"] == int(
                p["role_amount"]["lo"] > 0 and p["role_original"]["lo"] > 0
            )
            assert gate["amount"] == int(
                p["role_amount"]["hi"] < 0 and p["amount_original"]["lo"] > 0
            )
            expected = (
                "protection"
                if min(gate["cut"], gate["fidelity"]) == 0
                else "coverage"
                if not gate["benefit"]
                else "role"
                if gate["role"]
                else "amount"
                if gate["amount"]
                else "mixed"
            )
            assert gate["focus"] == expected


def test_height():
    reconcile("height", "height_drawing_scores", "predicted")


def test_direct():
    reconcile("direct", "supervision_drawing_scores", "mode")
