"""Reconcile all outcomes with Height and with target-level transitions."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "reports"


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="ascii") as f:
        return [
            {
                k: v
                if k in ("arm", "group", "mode", "control", "metric", "height", "truth")
                else int(v)
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
        ]


def scores():
    return {
        (v["group"], v["mode"], v["arm"]): v for v in read("branch_supervision_scores")
    }


def test_baselines_and_fixed_layouts():
    t = scores()
    assert len(t) == 24
    height = {r["group"]: r for r in read("selected_scores") if r["arm"] == "height"}
    for (g, mode, arm), r in t.items():
        assert (
            r["full"]
            <= r["direction"]
            <= r["kind"]
            <= r["oriented"]
            <= r["incidence"]
            <= r["both"]
            <= r["valid"]
            <= r["n"]
        )
        assert r["named"] <= r["complete"] <= r["valid"]
        assert (
            r["hits"]
            <= r["side"]
            <= r["typed"]
            <= r["match"]
            <= min(r["pred"], r["target"])
        )
        if arm == "height":
            assert all(r[k] == v for k, v in height[g].items())
        if mode == "fixed":
            keys = [
                "target",
                "pred",
                "match",
                "complete",
                "valid",
                "panels",
                "stitches",
                "both",
                "incidence",
                "oriented",
                "exact",
                "mode_named",
                "mode_hits",
            ]
            assert all(r[k] == t[g, "own", "height"][k] for k in keys)
    for g in height:
        assert {k: v for k, v in t[g, "own", "height"].items() if k != "mode"} == {
            k: v for k, v in t[g, "fixed", "height"].items() if k != "mode"
        }


def test_intervals_and_pairs():
    t = scores()
    pairs = read("branch_supervision_pairs")
    assert len(pairs) == 216
    for r in pairs:
        g, m, k = r["group"], r["mode"], r["metric"]
        a = t[g, m, "local"]
        b = t[g, m, r["control"]]
        assert r["gain"] - r["loss"] == a[k] - b[k]
        assert r["better"] + r["worse"] <= a["n"]
        assert r["better"] <= r["gain"] and r["worse"] <= r["loss"]
        assert r["delta"] == round(1e6 * (a[k] - b[k]) / a["n"])
        assert r["lo"] <= r["hi"]
        assert r["groups"] == {"all": 325, "novel": 42, "unseen": 111}[g]


def test_target_accounting():
    t = scores()
    keys = ["missing", "type", "donor", "amount", "hit"]
    transitions = read("branch_supervision_changes")
    assert len(transitions) == 90
    for (g, m, arm), r in t.items():
        if arm not in ("height", "local"):
            continue
        rows = [v for v in transitions if v["group"] == g and v["mode"] == m]
        assert len(rows) == 15
        flow = []
        for key in keys:
            if arm == "local":
                flow.append(sum(v[key] for v in rows))
            else:
                flow.append(sum(v[k] for v in rows if v["height"] == key for k in keys))
        assert [sum(flow[i:]) for i in range(5)] == [
            r[k] for k in ("target", "match", "typed", "side", "hits")
        ]
        if m == "fixed":
            assert all(
                not v["missing"]
                if v["height"] != "missing"
                else not sum(v[k] for k in keys[1:])
                for v in rows
            )


def test_decision():
    t = scores()
    [z] = read("branch_supervision_gate")
    a, b = t["all", "own", "local"], t["all", "own", "height"]
    f = t["all", "fixed", "local"]["direction"]
    for key, k, d in (
        ("gain", "direction", 5),
        ("order", "oriented", -5),
        ("program", "full", -2),
        ("named_side", "side", 0),
    ):
        assert z[key] == (a[k] >= b[k] + d)
    assert z["controls"] == all(
        a["direction"] > t["all", "own", m]["direction"] for m in ("global", "permuted")
    )
    assert z["fixed"] == (f > b["direction"])
    assert z["unseen"] == (
        t["unseen", "own", "local"]["direction"]
        >= t["unseen", "own", "height"]["direction"]
    )
    assert z["draw"] == all(z[k] for k in z.keys() - {"draw", "isolate"})
    assert z["isolate"] == (
        not z["draw"]
        and f >= b["direction"] + 5
        and all(f > t["all", "fixed", m]["direction"] for m in ("global", "permuted"))
    )
