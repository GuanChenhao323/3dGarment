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


def test_supplied_graph_bounds():
    table = {(r["group"], r["arm"]): r for r in records("edge_partition_scores")}
    forced = {
        r["group"]: r
        for r in records("supplied_connectivity")
        if r["arm"] == "graph_joint"
    }
    rows = records("edge_partition_gap")
    assert {(r["group"], r["arm"]) for r in rows} == {
        (g, k) for g in ("novel", "external_new") for k in ("joint", "balanced")
    }
    for r in rows:
        group, arm = r["group"], r["arm"]
        own = table[group, arm]
        assert r["n"] == own["n"] and 0 < r["paired"] <= r["n"] - r["failed"]
        assert r["paired"] >= r["positive"] >= max(r["larger"], r["dominant"])
        assert r["forced_incidence"] == r["paired"]
        for m in ("incidence", "oriented", "kind", "donor", "full"):
            assert 0 <= own[m] - r["auto_" + m] <= r["n"] - r["paired"]
            if arm == "joint":
                assert 0 <= forced[group][m] - r["forced_" + m] <= r["n"] - r["paired"]
        assert (
            r["forced_incidence"]
            >= r["forced_oriented"]
            >= r["forced_kind"]
            >= r["forced_donor"]
            >= r["forced_full"]
        )
        assert (
            min(
                r["legal_micro"],
                r["remaining_micro"],
                r["winner_micro"] - r["remaining_micro"],
            )
            >= -101
        )
        assert abs(r["total_micro"] - r["legal_micro"] - r["winner_micro"]) <= 2
        if r["paired"] == r["n"]:
            bound = next(
                v
                for v in records("edge_partition_bound")
                if (v["group"], v["arm"]) == (group, arm)
            )
            assert abs(r["drop_micro"] - bound["drop_micro"]) <= 1
