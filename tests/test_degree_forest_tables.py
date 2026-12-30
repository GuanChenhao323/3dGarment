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


def test_paired_degrees():
    rows = records("degree_forest_scores")
    table = {(r["group"], r["arm"]): r for r in rows}
    assert len(table) == len(rows) == 24
    for r in records("image_center_scores"):
        if r["arm"] == "joint":
            assert table[r["group"], "joint"] == {**r, "changed": 0}
    for r in rows:
        assert (
            r["n"] - r["failed"]
            >= r["panels"]
            >= r["external_count"]
            >= r["external"]
            >= r["self_contacts"]
            >= r["incidence"]
            >= r["oriented"]
            >= r["exact"]
            >= r["exact_full"]
        )
        assert (
            r["oriented"]
            >= r["available_shared"]
            >= r["selected_shared"]
            >= r["full"]
            >= r["exact_full"]
        )
        assert r["oriented"] >= r["kind"] >= r["donor"] >= r["selected_shared"]
    pairs = records("degree_forest_pairs")
    assert len({(r["group"], r["metric"], r["control"]) for r in pairs}) == 198
    for r in pairs:
        g, m = r["group"], r["metric"]
        n = table[g, "joint"]["n"]
        assert r["control"] in ("joint", "mean", "shift")
        diff = table[g, "aligned"][m] - table[g, r["control"]][m]
        assert r["higher"] - r["lower"] == diff
        assert abs(diff * 1e6 / n - r["delta"]) <= 1
        assert 0 <= r["higher"] + r["lower"] <= n
        assert r["lo"] <= r["hi"]
    a, b = "joint", "aligned"
    gate = {
        **{
            "over_" + k: int(
                table["novel", b]["incidence"] > table["novel", k]["incidence"]
            )
            for k in ("mean", "shift")
        },
        "novel": int(
            table["novel", b]["incidence"] - table["novel", a]["incidence"] >= 3
        ),
        "signed": int(
            table["novel", b]["oriented"] - table["novel", a]["oriented"] >= 1
        ),
        "external": int(
            table["external_new", b]["incidence"]
            >= table["external_new", a]["incidence"]
        ),
        "retain": int(
            min(table["all", b][m] - table["all", a][m] for m in ("oriented", "full"))
            >= -5
        ),
        "valid": int(not table["all", b]["failed"]),
    }
    assert records("degree_forest_gate") == [{**gate, "draw": int(all(gate.values()))}]

    e = records("degree_forest_evidence")
    assert {(r["group"], r["arm"]) for r in e} == {k for k in table if k[1] != "joint"}
    assert len(e) == 18
    for r in e:
        assert r["n"] == table[r["group"], r["arm"]]["n"]
        assert 0 <= r["positive"] <= r["supported"] <= r["n"]
        assert r["higher"] + r["lower"] + r["tie"] == r["supported"]
        if r["arm"] == "aligned":
            assert r["tie"] == r["supported"] and not r["delta_micro"]


def test_fit():
    c, p = records("degree_forest_fit")
    assert (c["arm"], p["arm"]) == ("constant", "image")
    assert c["pairs"] == p["pairs"] == 74 and c["n"] == p["n"] == 10000
    assert 0 < c["top"] < p["top"] <= 740000
    assert (
        p["lower"] == 74 and c["lower"] == 0 and 0 < p["loss_micro"] < c["loss_micro"]
    )
