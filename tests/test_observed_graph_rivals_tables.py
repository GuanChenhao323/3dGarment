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


def test_graph_rivals():
    data = records("observed_graph_rivals")
    assert len(data) == 4
    scores = {(r["group"], r["arm"]): r for r in records("observed_graph_scores")}
    previous = {
        r["group"]: r for r in records("edge_partition_gap") if r["arm"] == "joint"
    }
    assert {(r["group"], r["arm"]) for r in data} == {
        (g, k) for g in ("novel", "external_new") for k in ("joint", "observed")
    }
    for r in data:
        own = scores[r["group"], r["arm"]]
        assert own["n"] == r["n"] == r["failed"] + r["auto_incidence"] + r["wrong"]
        assert r["n"] == r["failed"] + r["forced_incidence"]
        for m in ("incidence", "oriented", "kind", "donor", "full"):
            assert 0 <= own[m] - r["auto_" + m] <= r["failed"]
            if r["arm"] == "joint":
                assert (
                    0
                    <= previous[r["group"]]["forced_" + m] - r["forced_" + m]
                    <= r["failed"]
                )
        assert (
            r["forced_incidence"]
            >= r["forced_oriented"]
            >= r["forced_kind"]
            >= r["forced_donor"]
            >= r["forced_full"]
        )
        assert r["wrong"] == sum(r[k] for k in ("layout", "graph_only", "neither"))
        assert r["wrong"] == sum(r[k] for k in ("seen_decisive", "new_only", "tie"))
        assert r["layout"] + r["new_only"] <= r["wrong"]
