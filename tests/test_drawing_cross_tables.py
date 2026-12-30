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


def test_three_drawings_crossed():
    t = {
        (r["group"], r["drawing"], r["assignment"], r["stage"]): r
        for r in records("drawing_cross")
    }
    old = {
        (r["group"], r["arm"]): r
        for r in records("joint_timing_scores")
        if r["stage"] == "final"
    }
    assert len(t) == 108
    arms = ("free", "a", "m")
    lim = records("drawing_cross_limits")
    assert len(lim) == 18
    for x in lim:
        g, k = x["group"], x["drawing"]
        a = t[g, k, k, "final"]
        assert x["joint"] <= x["fixed"] == a["fixed"]
        assert x["fixed"] + x["add_union"] <= x["n"] and x["add_" + k] == 0
        assert (
            max(x["add_" + v] for v in arms)
            <= x["add_union"]
            <= sum(x["add_" + v] for v in arms)
        )
        tag = {"free": "free", "a": "aa", "m": "ma"}[k]
        if (g, tag) in old:
            r = old[g, tag]
            for f in ("joint", "verified"):
                assert x[f] == r[f]
            assert (
                a["own"] == r["self_pass"]
                and a["cut"] == r["t1_fail"]
                and a["correct"] == r["full_rule"]
            )
        for v in arms:
            for stage in ("raw", "final"):
                r = t[g, k, v, stage]
                assert r["fixed"] <= min(
                    r["directed"], r["correct"], r["own"], r["n"] - r["cut"]
                )
                assert (
                    r["directed"] <= r["complete"] <= r["n"]
                    and r["hits"] <= r["matched"]
                )
                for f in ("matched", "complete", "correct"):
                    assert r[f] == t[g, v, v, "final"][f]
                for f in ("own", "cut"):
                    assert r[f] == t[g, k, k, stage][f]
