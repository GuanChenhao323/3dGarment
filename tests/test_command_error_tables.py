import csv
from pathlib import Path


def records(name):
    with (
        Path(__file__)
        .resolve()
        .parents[1]
        .joinpath("reports", name + ".csv")
        .open(encoding="utf8") as f
    ):
        return [
            {k: int(v) if v.lstrip("-").isdigit() else v for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


def test_mismatch_accounting():
    t = {r["group"]: r for r in records("command_misses")}
    by = {r["group"]: r for r in records("early_gather_flow") if r["group"] in t}
    aa = {
        r["group"]: r
        for r in records("early_gather_scores")
        if r["arm"] == "aa" and r["group"] in t
    }
    c = records("command_errors")
    assert len(c) == 30 and len(t) == 3
    for group, r in t.items():
        assert all(r[k] == by[group][k] for k in ("signed", "kind", "donor", "n"))
        assert r["full"] == by[group]["amount"]
        assert (r["fixed"], r["fixed_full"], r["joint"]) == tuple(
            aa[group][f] for f in ("complete", "full_rule", "joint")
        )
        assert r["role"] == r["signed"] - r["donor"]
        assert r["type_fixed"] <= r["role_fixed"] <= r["role"]
        assert (
            r["one_edit"] <= r["one_class"] <= r["signed"] - r["full"] <= r["min_edits"]
        )
        a = [v for v in c if v["group"] == group]
        assert len(a) == len({v["error"] for v in a}) == 10
        for v in a:
            assert v["am_joint"] <= v["both"] <= min(v["fixed_alone"], v["a_complete"])
            assert max(v["one_stitch"], v["a_complete"], v["m_complete"]) <= v["alone"]
            assert v["fixed_one"] <= v["fixed_alone"] <= v["matched_errors"]
            assert v["forced"] <= r["signed"] - r["full"]
        assert sum(v["fixed_alone"] for v in a) <= r["fixed"] - r["fixed_full"]
        if not r["ambiguous"]:
            assert sum(v["alone"] for v in a) == r["one_class"]
    (gate,) = records("command_error_gate")
    elig = [
        v
        for v in c
        if v["group"] == "all"
        and "_to_" in v["error"]
        and v["both"] >= 5
        and v["alone"] >= 10
    ]
    assert len(elig) == gate["eligible"]
    assert gate["winner"] == (
        min(elig, key=lambda v: (-v["both"], -v["alone"], v["error"]))["error"]
        if elig
        else "none"
    )
    assert gate["correspondence"] == int(
        not elig and t["all"]["role_fixed"] * 2 < t["all"]["role"]
    )
