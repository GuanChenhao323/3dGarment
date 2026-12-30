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


def test_crossed_sources():
    table = {(r["group"], r["arm"]): r for r in records("crossed_sets")}
    assert len(table) == 36
    for r in records("both_scores"):
        if r["arm"] == "untreated":
            continue
        s = table[r["group"], r["arm"][0] * 2]
        for k in s.keys() - {"same", "roster", "arm"}:
            assert r[k] == s[k]
    for (g, k), r in table.items():
        assert r["same"] == table[g, "jj"]["same"]
        assert (
            r["n"] - r["failed"]
            >= r["panels"]
            >= r["external_count"]
            >= r["external"]
            >= r["self_contacts"]
            >= r["incidence"]
            >= r["oriented"]
            >= r["exact"]
        )
        assert r["oriented"] >= r["kind"] >= r["donor"] >= r["full"]
        if k.startswith("t"):
            assert r["roster"] == r["n"] - r["failed"]
        else:
            assert r["roster"] <= table[g, k[0] * 2]["roster"]
            if not r["failed"]:
                assert r["roster"] == table[g, k[0] * 2]["roster"]
    pairs = records("crossed_sets_pairs")
    assert (
        len({(r["group"], r["arm"], r["control"], r["metric"]) for r in pairs}) == 126
    )
    for r in pairs:
        g, k, c, m = r["group"], r["arm"], r["control"], r["metric"]
        assert r["higher"] - r["lower"] == table[g, k][m] - table[g, c][m]
        if "t" not in k + c and k[1] == c[1]:
            assert r["higher"] + r["lower"] <= table[g, k]["n"] - table[g, k]["same"]
