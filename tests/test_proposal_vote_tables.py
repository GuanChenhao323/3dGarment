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


def test_candidate_selection_and_ceilings():
    rows = records("proposal_vote_scores")
    t = {(s["group"], s["arm"]): s for s in rows}
    assert len(t) == len(rows) == 42
    for source in ("height_scores", "boundary_energy_scores"):
        for r in records(source):
            key = (r["group"], r["arm"])
            if key in t:
                assert all(
                    t[key][k] == r[k]
                    for k in (
                        "incidence",
                        "exact",
                        "oriented",
                        "stitches",
                        "named",
                        "n",
                    )
                )
    for (g, k), v in t.items():
        assert v["n"] >= v["stitches"] >= v["incidence"] >= v["oriented"] >= v["exact"]
        for f in ("stitches", "incidence", "oriented", "exact", "named"):
            assert v[f] <= t[g, "any"][f]
            if g == "all":
                assert v[f] == sum(
                    t[u, k][f] for u in ("assignment", "complete", "incompatible")
                )
        if k == "vote":
            assert v["n"] == sum(r["selected"] for r in rows if r["group"] == g)
    assert t["incompatible", "height"]["incidence"] == 0
    assert t["assignment", "height"]["incidence"] == 138
    pairs = records("proposal_vote_pairs")
    assert len(pairs) == len({(r["group"], r["metric"]) for r in pairs}) == 15
    for r in pairs:
        g, f = r["group"], r["metric"]
        assert t[g, "vote"][f] - t[g, "height"][f] == r["higher"] - r["lower"]
    (gate,) = records("proposal_vote_gate")
    assert (
        gate["available"]
        == t["all", "any"]["incidence"] - 331
        == t["incompatible", "any"]["incidence"]
    )
    assert gate["draw"] + gate["selector"] + gate["diversify"] == 1
    assert gate["selector"] == int(not gate["draw"] and gate["available"] >= 25)
