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


def test_whole_program_sweep():
    rows = records("shared_interval_scores")
    scores = {(r["group"], r["arm"]): r for r in rows}
    assert len(rows) == len(scores) == 15
    old = {
        v["group"]: v
        for v in records("conditioned_count_scores")
        if (v["arm"], v["stage"]) == ("aa", "final")
    }
    for (g, k), v in scores.items():
        ref = scores[g, "median"]
        assert v["n"] == old[g]["n"]
        assert v["complete"] == old[g]["complete"] >= v["valid_side"] >= v["full"]
        assert v["full"] - ref["full"] == v["recovered"] - v["lost"]
        assert v["changed"] <= v["requests"]
        assert (
            v["gather_target"]
            >= v["gather_match"]
            >= v["gather_side"]
            >= v["gather_hits"]
        )
        assert v["hits"] - ref["hits"] == v["gather_hits"] - ref["gather_hits"]
        assert all(
            v[m] == ref[m]
            for m in (
                "valid_side",
                "gather_match",
                "gather_side",
                "gather_target",
                "requests",
                "bundles",
                "affected",
            )
        )
        if k == "median":
            assert v["full"] == old[g]["full_rule"] and v["hits"] == old[g]["hits"]
            assert v["changed"] == v["recovered"] == v["lost"] == 0
    pairs = records("shared_interval_pairs")
    assert len(pairs) == len({(r["group"], r["control"]) for r in pairs}) == 12
    for v in pairs:
        a, b = (scores[v["group"], k] for k in ("visual", v["control"]))
        assert a["full"] - b["full"] == v["higher"] - v["lower"]
        assert abs(v["delta"] - (a["full"] - b["full"]) * 1e6 / a["n"]) <= 0.51
    (gate,) = records("shared_interval_gate")
    visual = scores["all", "visual"]["full"]
    base = scores["all", "median"]["full"]
    assert gate["plus_five"] == int(visual - base >= 5)
    assert gate["controls"] == int(
        visual > max(scores["all", k]["full"] for k in ("zero", "prior", "shift"))
    )
    assert gate["advance"] == gate["plus_five"] * gate["controls"]
    assert gate["positive"] == int(
        next(v for v in pairs if v["group"] == "all" and v["control"] == "median")["lo"]
        > 0
    )
