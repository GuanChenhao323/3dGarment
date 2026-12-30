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


def test_early_attribution():
    all_rows = records("early_program_stages")
    details = records("early_program_roles")
    assert len(all_rows) == len({(v["group"], v["category"]) for v in all_rows}) == 18
    assert len(details) == len({(v["group"], v["reason"]) for v in details}) == 15
    aa = {
        v["group"]: v
        for v in records("conditioned_count_scores")
        if v["arm"] == "aa" and v["stage"] == "final"
    }
    for g, r in aa.items():
        pop = [v for v in all_rows if v["group"] == g]
        assert sum(v["n"] for v in pop) == r["n"]
        assert sum(v["incomplete"] for v in pop) == r["n"] - r["complete"]
        assert sum(v["correct"] for v in pop) == r["joint"] == r["full_rule"]
        for v in pop:
            assert (
                sum(x for k, x in v.items() if k not in ("group", "category", "n"))
                == v["n"]
            )
            if v["category"] in ("under", "over", "graph"):
                assert v["n"] == v["incomplete"]
        for v in details:
            if v["group"] != g:
                continue
            assert v["n"] == sum(s[v["reason"]] for s in pop)
            assert (
                max(v["height"], v["mode"])
                <= v["either"]
                <= min(v["n"], v["height"] + v["mode"])
            )
            assert v["wrong"] == v["seam_equal"] + v["ease"] + v["gather"]
            if v["reason"] == "value":
                assert v["seam_equal"] == 0
            if v["reason"] == "correct":
                assert v["wrong"] == 0
            else:
                assert v["wrong"] >= v["n"]
