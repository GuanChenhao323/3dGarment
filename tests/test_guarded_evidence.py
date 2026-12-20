"""Check solver and independent scores across both experiments."""

import csv
from pathlib import Path


def data(name):
    with (Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")).open(
        encoding="utf8"
    ) as f:
        return [
            {k: int(v) if v.lstrip("-").isdigit() else v for k, v in z.items()}
            for z in csv.DictReader(f)
        ]


def test_fixed_cases():
    rows = data("sharedmove_counts")
    assert len(rows) == 8
    for z in rows:
        assert z["interval"] + z["archived"] + z["remaining"] == z["n"] == 42
        assert z["remaining"] == sum(
            z[k] for k in ("shared", "single", "unattributed", "witness", "open")
        )
        assert z["iterative_clean"] <= z["iterative"] <= z["witness"]
        assert z["archived"] + z["witness"] == z["lower"] == z["upper"] - z["open"]
        if (z["support"], z["arm"], z["drawing"]) == ("novel", "declared", "extended"):
            assert [
                z[k] for k in ("shared", "witness", "iterative_clean", "lower")
            ] == [1, 14, 3, 16]


def test_autonomous_denominators():
    def key(z):
        return (z["support"], z["arm"], z["method"])

    counts = {(key(z), z["stage"]): z for z in data("guardauto_counts")}
    pairs = {(key(z), z["metric"]): z for z in data("guardauto_pairs")}
    assert len(counts) == 30 and len(pairs) == 195
    for x in data("guardauto_flow"):
        k = key(x)
        b, a = counts[k, "before"], counts[k, "after"]
        assert x["n"] == sum(
            x[j]
            for j in (
                "generation_rejected",
                "relation_rejected",
                "solver_failed",
                "empty",
                "satisfied",
                "excluded",
                "retained",
                "changed",
            )
        )
        assert b["own"] == x["satisfied"] == a["own"] - x["changed"]
        assert (
            x["changed_joint"]
            <= x["changed_full_rule"]
            <= x["changed_complete"]
            <= x["changed"]
            <= x["reached"]
        )
        assert b["full_rule"] == a["full_rule"]
        for f in ("own", "verified", "joint", "t1_fail", "t2"):
            d = pairs[k, f]
            assert d["higher"] - d["lower"] == a[f] - b[f]
        if k == ("all", "program", "emitted"):
            assert (x["changed"], x["changed_complete"], x["changed_full_rule"]) == (
                15,
                2,
                0,
            )
            assert (a["own"], a["verified"], a["joint"]) == (171, 76, 64)
    assert data("guardauto_gate") == [{"promote": 0}]


def test_qualified_upper_bound():
    rows = data("guardbound_joint")
    assert len(rows) == 5
    for x in rows:
        assert x["upper"] == x["full_rule"] - x["interval"] - x["dual"] + x["both"]
        assert max(x["before"], x["after"]) <= x["either"] == x["upper"] - x["open"]
        assert x["upper"] <= x["full_rule"] <= x["complete"] <= x["n"] == 500
        if x["method"] == "emitted":
            assert x["both"] == 3 and x["before"] == x["upper"] == 64
