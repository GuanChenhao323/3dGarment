"""Reconcile connected replacements against the frozen first plan and candidate banks."""

import csv
from pathlib import Path


def read(name):
    with (Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")).open(
        encoding="ascii"
    ) as f:
        return [
            {
                k: v
                if k in ("group", "metric", "arm", "control", "bank", "family", "mode")
                else int(v)
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
        ]


def test_budgets_and_baseline():
    first = {r["group"]: r for r in read("count_vote_scores") if r["arm"] == "first"}
    distinct = {
        r["group"]: r for r in read("count_frontier_scores") if r["bank"] == "distinct"
    }
    scores = read("block_scores")
    tab = {(r["group"], r["arm"], r["budget"]): r for r in scores}
    assert len(scores) == len(tab) == 36
    for (g, a, b), r in tab.items():
        base = first[g]
        assert base["n"] == r["n"] == distinct[g]["n"]
        assert 0 <= r["empty"] <= r["n"] and r["n"] - r["empty"] <= r["width"] <= b * (
            r["n"] - r["empty"]
        )
        assert (
            r["exact"]
            <= r["sewn"]
            <= r["graph"]
            <= r["both"]
            <= min(r["stitches"], r["panels"])
            <= r["n"]
        )
        for k in ("graph", "sewn", "exact"):
            assert r[k] - base[k] == r["new_" + k]
        assert 0 <= r["outside"] <= r["new_sewn"]
        assert r["sewn"] - r["outside"] <= distinct[g]["sewn"]
        for k in ("stitches", "both", "graph", "sewn", "exact", "outside", "width"):
            assert base.get(k, 0) <= tab[g, a, 4][k] <= tab[g, a, 64][k]
    hist = read("block_limits")
    assert len(hist) == 18
    for r in hist:
        s = tab[r["group"], r["arm"], 64]
        assert r["cap"] + r["budget"] + r["exhausted"] == r["n"] == s["n"]
        assert 64 * r["budget"] <= s["width"] <= r["trials"] - r["invalid"]
        assert r["trials"] <= 4096 * r["n"]


def test_pairing_and_gate():
    t = {(r["group"], r["arm"], r["budget"]): r for r in read("block_scores")}
    pairs = read("block_pairs")
    assert len(pairs) == 54
    for p in pairs:
        g, m, b = p["group"], p["metric"], p["budget"]
        a, c = t[g, "two", b], t[g, p["control"], b]
        assert p["gain"] - p["loss"] == a[m] - c[m]
        assert p["gain"] <= a["new_" + m] and p["loss"] <= c["new_" + m]
        assert p["delta"] == round(1000000 * (a[m] - c[m]) / a["n"])
        assert p["plans"] <= a["n"] and p["lo"] <= p["hi"]
    z = t["novel", "two", 64]
    fields = {
        "serial": int(z["sewn"] - t["novel", "serial", 64]["sewn"] >= 3),
        "shift": int(z["sewn"] - t["novel", "shift_two", 64]["sewn"] >= 3),
        "outside": int(z["outside"] >= 2),
        "exact": int(
            t["unseen", "two", 64]["exact"] >= t["unseen", "serial", 64]["exact"]
        ),
    }
    assert read("block_gate") == [{**fields, "rank_lists": int(all(fields.values()))}]
