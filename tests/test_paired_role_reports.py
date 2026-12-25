"""Reconcile role corrections with S217 and the independent S223 grouping."""

import csv
from pathlib import Path


def read(name):
    with (Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")).open(
        encoding="ascii"
    ) as f:
        return [
            {
                k: v if k in ("arm", "control", "metric", "group", "stage") else int(v)
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
        ]


def scores():
    rows = read("paired_role_scores")
    out = {(r["group"], r["arm"]): r for r in rows}
    assert len(rows) == len(out) == 24
    return out


def test_base():
    table = scores()
    with (
        Path(__file__).resolve().parents[1] / "reports" / "plan_exchange_counts.csv"
    ).open(encoding="ascii") as f:
        for r in csv.DictReader(f):
            z = table[r["group"], "original"]
            assert z[r["metric"]] == int(r["aligned"])
            assert z["order"] == int(r["order"]) and z["n"] == int(r["n"])
    for (g, k), r in table.items():
        assert (
            0
            <= r["amounts"]
            <= r["sides"]
            <= r["sites"]
            <= r["count"]
            <= r["order"]
            <= r["n"]
        )
        if g == "all":
            for f in ("n", "order", "count", "sites", "sides", "amounts"):
                assert r[f] == table["repeat", k][f] + table["singleton", k][f]


def test_effects():
    table = scores()
    rows = read("paired_role_pairs")
    assert (
        len(rows)
        == len({(r["group"], r["arm"], r["control"], r["metric"]) for r in rows})
        == 144
    )
    for r in rows:
        g, m = r["group"], r["metric"]
        d = table[g, r["arm"]][m] - table[g, r["control"]][m]
        assert r["gain"] - r["loss"] == d and r["gain"] + r["loss"] <= r["n"]
        assert abs(d * 1e6 / r["n"] - r["delta_ppm"]) <= 0.5001
        assert r["lo"] <= r["hi"] and r["cluster_lo"] <= r["cluster_hi"]
        assert (
            r["plans"]
            == {
                "all": 308,
                "repeat": 67,
                "singleton": 241,
                "separated": 227,
                "unseen": 109,
                "novel": 41,
            }[g]
        )


def test_decision():
    rows = {
        (r["group"], r["control"], r["metric"]): r
        for r in read("paired_role_pairs")
        if r["arm"] == "paired"
    }
    (gate,) = read("paired_role_gate")
    z = rows["all", "original", "sides"]
    assert gate["gain5"] == (z["gain"] - z["loss"] >= 5)
    assert gate["positive"] == (rows["all", "independent", "sides"]["cluster_lo"] > 0)
    assert gate["controls"] == all(
        rows["all", k, "sides"]["delta_ppm"] > 0 for k in ("independent", "ce")
    )
    assert gate["amounts"] == all(
        rows["all", k, "amounts"]["delta_ppm"] >= 0
        for k in ("independent", "ce", "original")
    )
    assert gate["separated"] == all(
        rows["separated", "original", k]["delta_ppm"] >= 0 for k in ("amounts", "sides")
    )
    assert gate.pop("advance") == all(gate.values())


def test_advantage_stages():
    stages = ["assignment", "individual", "disputed", "complete"]
    table = {r["arm"]: r for r in read("paired_role_steps")}
    assert len(table) == 4
    for row in table.values():
        assert row["plans"] == 20 and row["pairs"] + row["same"] + row["missing"] == 617
        for tail in ("", "_ppm"):
            hits = [row[k + tail] for k in stages]
            assert hits == sorted(hits, reverse=True) and 0 <= hits[-1] <= hits[0] <= (
                1000000 if tail else row["pairs"]
            )
    effects = read("paired_role_steps_pairs")
    assert len(effects) == 8
    a = table["paired"]
    for z in effects:
        b = table[z["control"]]
        f = z["stage"]
        assert a[f] - b[f] == z["gain"] - z["loss"]
        assert abs(a[f + "_ppm"] - b[f + "_ppm"] - z["delta_ppm"]) <= 1
        assert z["lo"] <= z["hi"]
    (d,) = read("paired_role_drop")
    vals = [1000000] + [a[f + "_ppm"] for f in stages]
    drops = [vals[i] - vals[i + 1] for i in range(4)]
    assert drops[stages.index(d["stage"])] >= max(drops) - 2
