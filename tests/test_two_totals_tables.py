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


def test_two_given_counts():
    tab = {(v["group"], v["arm"]): v for v in records("two_totals_scores")}
    ref = {v["group"]: v for v in records("edge_partition_gap") if v["arm"] == "joint"}
    assert len(tab) == 12
    for arm in ("self", "near", "rotate"):
        row = tab["novel", arm]
        assert row["n"] == 42 and tab["external_new", arm]["n"] == 14
        for k in row:
            if k not in ("group", "arm", "median_micro"):
                assert row[k] == tab["seen", arm][k] + tab["absent", arm][k]
    for r in tab.values():
        assert (
            r["n"] - r["failed"]
            == r["panels"]
            >= r["external_count"]
            >= r["external"]
            >= r["self_contacts"]
            >= r["incidence"]
            >= r["oriented"]
            >= r["exact"]
        )
        assert r["oriented"] >= r["kind"] >= r["donor"] >= r["full"]
        assert r["positive"] <= r["panels"] and r["reuse"] <= r["panels"]
    changes = records("two_totals_pairs")
    assert len(changes) == 40
    for r in changes:
        g, m, k = r["group"], r["metric"], r["control"]
        assert r["higher"] + r["lower"] + r["tie"] == r["n"]
        if m == "smaller_gap":
            continue
        a = tab[g, "self"]
        assert a["n"] == r["n"]
        if k in ("auto", "named"):
            if g not in ref:
                continue
            b = ref[g][("auto_" if k == "auto" else "forced_") + m]
        else:
            b = tab[g, k][m]
        assert a[m] - b == r["higher"] - r["lower"]
