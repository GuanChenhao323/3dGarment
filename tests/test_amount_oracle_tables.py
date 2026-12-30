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


def test_exact_number_and_redrawing():
    rows = records("amount_oracle_scores")
    scores = {(r["group"], r["arm"]): r for r in rows}
    assert len(rows) == len(scores) == 9
    split = records("amount_oracle_pairs")
    assert len(split) == len({(z["group"], z["same"]) for z in split}) == 6
    (values,) = [
        r
        for r in records("early_program_roles")
        if r["reason"] == "value" and r["group"] == "all"
    ]
    for g, n in (("all", 54), ("gather", 43), ("ease", 11)):
        a, b, c = (scores[g, k] for k in ("original", "late", "early"))
        sub = [r for r in split if r["group"] == g]
        assert sum(r["n"] for r in sub) == n
        assert a["joint"] == a["full_rule"] == 0
        assert a["complete"] == b["complete"] == b["full_rule"] == n
        assert a["changed_commands"] == values["wrong" if g == "all" else g]
        for r in (a, b, c):
            assert a["changed_commands"] == r["changed_commands"]
            assert (
                n
                == r["n"]
                == sum(
                    r[z]
                    for z in (
                        "valid",
                        "solver_failed",
                        "relation_rejected",
                        "generation_rejected",
                    )
                )
            )
            assert r["peak_um"] <= 10000
            assert r["joint"] <= min(r["self_pass"], r["full_rule"], r["verified"])
            assert r["verified"] <= r["strict"] <= min(r["complete"], r["t2"])
        assert sum(r["gain"] + r["both"] for r in sub) == c["joint"]
        assert sum(r["loss"] + r["both"] for r in sub) == b["joint"]
        assert all(
            r["over_10"] <= r["n"] and r["gain"] + r["loss"] + r["both"] <= r["n"]
            for r in sub
        )
    for arm in ("original", "late", "early"):
        for k in (
            "n",
            "changed_commands",
            "complete",
            "t1_fail",
            "full_rule",
            "t2",
            "strict",
            "self_pass",
            "verified",
            "joint",
        ):
            assert (
                scores["all", arm][k]
                == scores["gather", arm][k] + scores["ease", arm][k]
            )
