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


def test_fixed_panel_planner():
    rows = records("edge_partition_scores")
    table = {(r["group"], r["arm"]): r for r in rows}
    assert len(table) == len(rows) == 12
    for r in records("both_scores"):
        if r["arm"] == "joint":
            assert table[r["group"], "joint"] == r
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
    pairs = records("edge_partition_pairs")
    assert len({(r["group"], r["metric"], r["control"]) for r in pairs}) == 66
    for r in pairs:
        g, m = r["group"], r["metric"]
        n = table[g, "joint"]["n"]
        assert r["control"] == "joint"
        diff = table[g, "balanced"][m] - table[g, "joint"][m]
        assert r["higher"] - r["lower"] == diff
        assert abs(diff * 1e6 / n - r["delta"]) <= 1
        assert 0 <= r["higher"] + r["lower"] <= n
        assert r["lo"] <= r["hi"]
    a, b = "joint", "balanced"
    gate = {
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
    assert records("edge_partition_gate") == [{**gate, "draw": int(all(gate.values()))}]
    bound = records("edge_partition_bound")
    assert {(r["group"], r["arm"]) for r in bound} == set(table)
    for r in bound:
        assert table[r["group"], r["arm"]]["n"] == r["n"] >= r["decreased"] >= 0
        assert min(r[k + "_micro"] for k in ("before", "after", "drop")) >= 0
