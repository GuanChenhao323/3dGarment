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


def test_conditional_contacts():
    table = {(r["group"], r["arm"]): r for r in records("both_scores")}
    assert len(table) == 18
    for r in records("connectivity_joint"):
        if r["arm"] == "joint":
            assert r.items() <= table[r["group"], "joint"].items()
    for r in records("design_inventory_scores"):
        if r["arm"] == "joint":
            assert r.items() <= table[r["group"], "joint"].items()
    for r in records("layout_scale_reach"):
        if r["arm"] == "emitted" and (r["group"], "joint") in table:
            for k in ("selected_shared", "available_shared"):
                assert r[k] == table[r["group"], "joint"][k]
    for r in table.values():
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
    pairs = records("both_pairs")
    assert len({(r["group"], r["metric"], r["control"]) for r in pairs}) == 132
    for r in pairs:
        g, k, m = r["group"], r["control"], r["metric"]
        assert r["higher"] - r["lower"] == table[g, "both"][m] - table[g, k][m]
    a = table["all", "both"]
    j = table["all", "joint"]
    novel = table["novel", "both"]["incidence"]
    gate = {
        "novel": int(novel >= table["novel", "joint"]["incidence"] + 3),
        "external": int(
            table["external_new", "both"]["incidence"]
            > table["external_new", "joint"]["incidence"]
        ),
        "retain": int(all(a[k] >= j[k] for k in ("incidence", "oriented", "full"))),
        "conditional": int(novel > table["novel", "untreated"]["incidence"]),
    }
    assert records("both_gate") == [{**gate, "draw": int(all(gate.values()))}]
