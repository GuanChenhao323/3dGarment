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


def test_minimum_sources():
    data = records("neighbor_closure")
    t = {(r["group"], r["arm"], r["stage"]): r for r in data}
    assert len(t) == len(data) == 32
    prior = {
        r["arm"]: r for r in records("contact_votes_scores") if r["group"] == "novel"
    }
    for (g, a, m), r in t.items():
        assert r["n"] == {"novel": 42, "external_new": 14, "miss": 34, "absent": 13}[g]
        assert r["n"] == r["found"] + r["unknown"] + r["infeasible"]
        assert r["found"] == r["joint"] + r["one"] + r["two"] + r["more"]
        assert 0 <= r["max_sources"] <= 16
        assert (r["max_sources"] > 2) == (r["more"] > 0)
        if g == "novel":
            assert r["joint"] == prior["joint"]["right_three" if m == "triple" else m]
        if g in ("miss", "absent"):
            assert not r["joint"]
        stages = ("triple", "incidence", "oriented", "exact")
        if m != "triple":
            prev = t[g, a, stages[stages.index(m) - 1]]
            for cols in [
                ("joint",),
                ("joint", "one"),
                ("joint", "one", "two"),
                ("found",),
            ]:
                assert (
                    sum(r[c] for c in cols)
                    <= sum(prev[c] for c in cols) + prev["unknown"]
                )
    changes = records("neighbor_closure_pairs")
    assert len(changes) == 16
    for r in changes:
        a, b = (t[r["group"], k, r["stage"]] for k in ("near", "shift"))
        assert r["n"] == r["gain"] + r["loss"] + r["tie"] + r["unresolved"]
        assert abs(a["found"] - b["found"] - r["gain"] + r["loss"]) <= r["unresolved"]
