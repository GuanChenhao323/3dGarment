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


def test_supplied_steps():
    table = {(r["group"], r["arm"]): r for r in records("supplied_connectivity")}
    earlier = {(r["group"], r["arm"]): r for r in records("crossed_sets")}
    assert len(table) == 12
    for (g, k), r in table.items():
        step, reader = k.split("_")
        assert r["n"] == r["panels"] + sum(
            v for f, v in r.items() if f.startswith("fail_")
        )
        assert (
            r["panels"]
            >= r["external_count"]
            >= r["external"]
            >= r["self_contacts"]
            >= r["incidence"]
            >= r["oriented"]
            >= r["exact"]
        )
        assert r["oriented"] >= r["kind"] >= r["donor"] >= r["full"]
        if step == "names":
            w = earlier[g, "t" + reader[0]]
            for f in set(w) & set(r) - {"arm"}:
                assert w[f] == r[f]
        else:
            assert r["external"] == r["panels"]
            if step == "graph":
                assert r["incidence"] == r["panels"]
    pairs = records("supplied_connectivity_pairs")
    assert len({(r["group"], r["arm"], r["control"], r["metric"]) for r in pairs}) == 40
    for r in pairs:
        g, k, c, m = r["group"], r["arm"], r["control"], r["metric"]
        assert r["higher"] - r["lower"] == table[g, k][m] - table[g, c][m]
