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


def test_graph_recombination_ceiling():
    t = records("local_graph_support")
    prior = {
        r["group"]: r for r in records("proposal_vote_scores") if r["arm"] == "any"
    }
    assert len(t) == 3
    for r in t:
        assert r["n"] == sum(
            r[k] for k in ("present", "histogram", "ports", "graph", "found", "capped")
        )
        assert r["present"] == prior[r["group"]]["incidence"]
        assert r["capped"] == 0 and r["peak"] < 20000
    assert {s["group"]: s["found"] for s in t} == {"all": 2, "unseen": 0, "novel": 0}
