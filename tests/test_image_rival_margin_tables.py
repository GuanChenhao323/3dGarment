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


def test_reference_only_margin():
    rows = records("image_rival_margin")
    assert len(rows) == 16
    piv = {(r["group"], r["arm"], r["view"]): r for r in rows}
    assert len(piv) == len(rows)
    old = {(r["group"], r["arm"]): r for r in records("observed_graph_rivals")}
    for r in rows:
        g, k, v = r["group"], r["arm"], r["view"]
        ref = old[g if g == "external_new" else "novel", k]
        if g in ("miss", "seen_decisive"):
            assert r["n"] == ref[{"miss": "wrong", "seen_decisive": "seen_decisive"}[g]]
        else:
            assert r["n"] == ref["n"]
        assert r["n"] == r["higher"] + r["lower"] + r["tie"] + r["failed"]
        assert r["n"] >= r["distinct"] > 0
        if v == "rotate":
            assert r["distinct"] == r["n"]
        if not r["failed"]:
            assert r["actual_win"] == piv[g, k, "near"]["actual_win"]
        if g == "seen_decisive":
            assert r["actual_win"] == 0
        if g == "miss":
            assert r["actual_win"] <= ref["new_only"]
        if g in ("novel", "external_new"):
            assert r["distinct"] == piv[g, "joint", v]["distinct"]
            assert r["same_graph"] == piv[g, "joint", v]["same_graph"]
