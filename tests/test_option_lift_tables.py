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


def test_paired_selection():
    rows = records("option_lift_scores")
    table = {(r["group"], r["arm"]): r for r in rows}
    assert len(table) == len(rows) == 18
    for r in records("contact_votes_scores"):
        if r["arm"] == "joint":
            a = table[r["group"], "joint"]
            assert a["triple"] == r["right_three"]
            assert all(
                a[k] == v
                for k, v in r.items()
                if k not in ("right_two", "right_three", "seen_three")
            )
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
    pairs = records("option_lift_pairs")
    assert len({(r["group"], r["metric"], r["control"]) for r in pairs}) == 132
    for r in pairs:
        g, m = r["group"], r["metric"]
        n = table[g, "joint"]["n"]
        assert r["control"] in ("joint", "shift")
        diff = table[g, "local"][m] - table[g, r["control"]][m]
        assert r["higher"] - r["lower"] == diff
        assert abs(diff * 1e6 / n - r["delta"]) <= 1
        assert 0 <= r["higher"] + r["lower"] <= n
        assert r["lo"] <= r["hi"]
    a, b = "joint", "local"
    gate = {
        "over_shift": int(
            table["novel", b]["incidence"] > table["novel", "shift"]["incidence"]
        ),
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
    assert records("option_lift_gate") == [{**gate, "draw": int(all(gate.values()))}]


def test_visible_changes():
    table = {(v["group"], v["arm"]): v for v in records("option_lift_scores")}
    coverage = {
        (v["group"], v["stage"]): v
        for v in records("neighbor_closure")
        if v["arm"] == "near"
    }
    edits = records("option_lift_edits")
    assert len(edits) == 12
    for v in edits:
        g = v["group"]
        r = table[g, v["arm"]]
        assert r["n"] >= r["triple"] >= r["incidence"]
        assert (
            r["n"] - r["failed"]
            >= v["changed"]
            >= v["multi"]
            >= v["multi_graph"]
            >= v["multi_order"]
        )
        assert v["unseen_layout"] >= v["unseen_totals"]
        if g in ("novel", "external_new"):
            for k in ("triple", "incidence", "oriented", "exact"):
                assert r[k] <= coverage[g, k]["found"]
