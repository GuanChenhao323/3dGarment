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


def test_distinct_contact_ladder():
    tab = {(r["group"], r["arm"]): r for r in records("distinct_contacts")}
    two = {v["group"]: v for v in records("two_totals_scores") if v["arm"] == "self"}
    graph = {
        v["group"]: v
        for v in records("supplied_connectivity")
        if v["arm"] == "graph_joint"
    }
    auto = {
        v["group"]: v for v in records("image_center_scores") if v["arm"] == "joint"
    }
    assert len(tab) == 14
    for (g, a), r in tab.items():
        n = r["n"]
        assert n == {"novel": 42, "external_new": 14}[g]
        ok = n - r["node_limit"] - r["infeasible"]
        assert (
            ok
            >= r["panels"]
            >= r["external_count"]
            >= r["external"]
            >= r["self_contacts"]
            >= r["incidence"]
            >= r["oriented"]
            >= r["exact"]
        )
        assert r["oriented"] >= r["kind"] >= r["donor"] >= r["full"]
        assert ok >= r["k"] >= r["partners"]
        if a not in ("a", "t"):
            assert ok == r["k"]
        if a in ("tkn", "tkp", "graph"):
            assert ok == r["roster"]
        if a in ("tkp", "graph"):
            assert ok == r["partners"] == r["external"]
        if a in ("a", "t", "graph"):
            ref = {"a": auto, "t": two, "graph": graph}[a][g]
            for k in ("n", "incidence", "oriented", "exact", "kind", "donor", "full"):
                assert r[k] == ref[k]
    rows = records("distinct_contacts_pairs")
    assert (
        len(rows)
        == len({(r["group"], r["arm"], r["control"], r["metric"]) for r in rows})
        == 60
    )
    for r in rows:
        g, k = r["group"], r["metric"]
        a, b = tab[g, r["arm"]], tab[g, r["control"]]
        assert r["higher"] + r["lower"] + r["tie"] == a["n"] == r["n"]
        assert a[k] - b[k] == r["higher"] - r["lower"]
