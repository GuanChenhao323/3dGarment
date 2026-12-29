"""Check the selected-plan tables against both frozen controls and full training support."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "reports"


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="ascii") as f:
        return [
            {
                k: v
                if k in ("arm", "group", "truth", "metric", "policy", "family")
                else int(v)
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
        ]


def test_branch_replays():
    src = {(r["group"], r["family"]): r for r in read("call_type_origins")}
    effects = {
        (r["group"], r["arm"], r["family"]): r for r in read("branch_role_effects")
    }
    totals = {(r["group"], r["arm"]): r for r in read("branch_role_totals")}
    assert len(effects) == 84 and len(totals) == 12
    for (g, m, f), r in effects.items():
        old = effects[g, "aligned", f]
        assert r["direction"] <= r["kind"] <= r["n"] == old["n"]
        assert r["better"] + r["worse"] + r["ties"] == totals[g, m]["n"]
        assert r["net"] == r["gain"] - r["loss"] == old["kind"] - r["kind"]
        if f == "both":
            for k in ("kind", "n", "direction", "net", "gain", "loss"):
                assert r[k] == sum(effects[g, m, key][k] for key in ("cuff", "sleeve"))
        else:
            assert old["n"] == src[g, f]["segments"]
            assert old["n"] - old["kind"] == src[g, f]["errors"]
    for row in read("wide_source_forced"):
        if row["arm"] == "greedy64":
            g = row["group"]
            v = totals["tested" if g == "structure" else g, "aligned"]
            assert all(v[k] == row[k] for k in ("kind", "direction", "n"))


def test_branch_decision():
    [r] = [
        v
        for v in read("branch_role_effects")
        if (v["group"], v["family"], v["arm"]) == ("role", "both", "local_shift")
    ]
    t = {
        v["arm"]: v["kind"] for v in read("branch_role_totals") if v["group"] == "role"
    }
    [gate] = read("branch_role_gate")
    assert gate["segments"] == (r["net"] >= 10)
    assert gate["designs"] == (r["better"] > r["worse"])
    assert gate["complete"] == (t["aligned"] >= t["local_shift"])
    assert gate["advance"] == all(gate[k] for k in ("segments", "designs", "complete"))
