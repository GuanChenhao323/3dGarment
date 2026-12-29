"""Check the selected-plan tables against both frozen controls and full training support."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "reports"


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="ascii") as f:
        return [
            {
                k: v
                if k in ("arm", "group", "control", "metric", "policy", "truth")
                else int(v)
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
        ]


def scores(name):
    return {(v["group"], v["arm"]): v for v in read(name)}


def test_controls_and_paired():
    t = scores("wide_source_scores")
    assert len(t) == 15
    for key, v in scores("selected_scores").items():
        if key in t:
            assert t[key] == v
    rows = read("wide_source_pairs")
    assert len(rows) == 108
    for r in rows:
        g, m, k = r["group"], r["control"], r["metric"]
        a = t[g, "greedy64"]
        assert a[k] - t[g, m][k] == r["gain"] - r["loss"]
        assert r["lo"] <= r["delta"] <= r["hi"]
    for r in read("wide_source_copies"):
        assert r["copy_full"] == t[r["group"], r["arm"]]["full"] + r["gain"] - r["loss"]


def test_named_forcing_and_partitions():
    f = scores("wide_source_forced")
    assert len(f) == 6
    for r in read("source_list_depth"):
        if r["k"] == 64 and r["group"] == "novel":
            m = r["arm"] + "64"
            s = f["structure", m]
            assert (s["n"], s["available"], s["median"]) == (
                r["structure"],
                r["role"],
                r["median"],
            )
            assert f["role", m]["n"] == r["role"]
            assert f["role", m]["direction"] == s["direction"]
            if m == "greedy64":
                assert f["supported", m]["n"] == r["shared"]
    for v in f.values():
        assert v["full"] <= v["direction"] <= v["kind"] <= v["n"]
        assert v["direction"] <= v["available"] and v["full"] <= v["median"]
    for r in read("wide_source_confusion"):
        assert r["n"] == r["seam_equal"] + r["ease"] + r["gather"]
        assert r[r["truth"]] == r["side_error"] + r["amount_error"] + r["correct"]
    for r in read("wide_source_losses"):
        assert (
            sum(v for k, v in r.items() if k.startswith("miss_")) + r["full"]
            == r["n"]
            == 24
        )


def test_wide_decision():
    t = scores("wide_source_scores")
    s = t["novel", "greedy64"]
    [r] = read("wide_source_gate")
    assert r["novel"] == (s["oriented"] >= t["novel", "height"]["oriented"] + 3)
    assert r["others"] == all(
        s["oriented"] > t["novel", m]["oriented"] for m in ("greedy", "top64")
    )
    assert r["roles"] == all(
        s["direction"] > t["novel", m]["direction"] for m in ("greedy", "height")
    )
    for k, j, d in (("all", "oriented", 5), ("programs", "full", 2)):
        assert r[k] == (t["all", "greedy64"][j] >= t["all", "height"][j] - d)
    assert r["advance"] == all(v for k, v in r.items() if k != "advance")
