"""Verify cross-experiment denominators and ceilings from aggregate data alone."""

import csv
from fractions import Fraction
from pathlib import Path


def load(name):
    with (Path(__file__).parents[1] / "reports" / (name + ".csv")).open(
        encoding="ascii", newline=""
    ) as f:
        return [
            {k: int(x) if x.removeprefix("-").isdigit() else x for k, x in v.items()}
            for v in csv.DictReader(f)
        ]


def test_learning_competition_is_only_a_bound():
    rows = load("incident_competition")
    coverage = next(
        v
        for v in load("local_recombination")
        if v["menu"] == "top_two"
        and v["stage"] == "incidence"
        and v["support"] == "novel"
    )
    for method in ("joint", "marginal", "factorized"):
        g = {r["support"]: r for r in rows if r["method"] == method}
        assert g["all"]["n"] == coverage["feasible"] == 23
        assert g["wrong"]["n"] == 23 - g["all"]["sum_correct"] == 16
        assert g["added"]["n"] == 12 and g["added"]["win"] < 3
        for k in ("win", "loss", "tie", "n", "sum_correct"):
            assert g["all"][k] == g["prior"][k] + g["added"][k]
        assert g["all"]["loss"] == g["wrong"]["loss"]
        assert all(
            r["n"] == r["win"] + r["loss"] + r["tie"] and not r["limit"]
            for r in g.values()
        )


def test_inventory_paths_and_execution():
    cap = {r["support"]: r for r in load("program_capacity")}
    ceiling = {r["support"]: r for r in load("program_ceiling")}
    for group, r in cap.items():
        z = ceiling[group]
        for k in (
            "n",
            "complete",
            "bundle_side",
            "bundle_three",
            "typed",
            "joint",
            "declared",
        ):
            assert r[k] == z[k]
        assert (
            r["witnesses"] == r["bundle_three"]
            and not r["capped"]
            and not r["ambiguous"]
        )
        assert r["complete"] >= r["seam_kind"] >= r["seam_side"] >= r["seam_three"]
        assert (
            r["complete"] >= r["bundle_kind"] >= r["bundle_side"] >= r["bundle_three"]
        )
        assert z["attainable"] == z["joint"] + z["increase"] <= r["bundle_three"]
        assert (
            z["numeric"]
            == z["bundle_side"] - z["bundle_three"]
            == z["ease_only"] + z["gather_only"] + z["either"] + z["both"]
        )
        assert (
            z["typed"] + z["typed_number"]
            == z["typed_side"]
            == z["complete"] - z["typed_wrong_type"] - z["typed_wrong_side"]
        )
        assert z["unknown"] == 0
    assert (
        ceiling["all"]["increase"]
        == ceiling["added"]["n"]
        == ceiling["repeated"]["increase"]
        == 6
    )
    assert ceiling["declared"]["numeric"] == 18


def test_nested_amounts_and_selection():
    rows = load("amount_resolution")
    cap = load("program_capacity")[0]
    g = {k: [r for r in rows if r["types"] == k] for k in ("free", "typed")}
    for k, v in g.items():
        assert (
            len(v) == 6
            and v[0]["full_rule"] == cap["typed" if k == "typed" else "bundle_three"]
        )
        for field in ("full_rule", "on_declared", "restored"):
            values = [r[field] for r in v]
            assert values == sorted(values)
        assert all(
            r["n"] == 500 and r["blocked"] == 18 and r["declared"] == 100 for r in v
        )
    for a, b in zip(g["free"], g["typed"], strict=True):
        assert a["resolution"] == b["resolution"] and a["full_rule"] >= b["full_rule"]
        assert a["on_declared"] == 82 + a["restored"] >= b["on_declared"]
    assert next(r["resolution"] for r in g["free"] if r["restored"] >= 12) == "d3"


def test_donor_assignments_agree_with_original_and_pooled_results():
    source = next(
        v
        for v in load("typed_transfer_scores")
        if v["method"] == "typed" and v["support"] == "all"
    )
    rows = load("program_exchange")

    def mean(r):
        return Fraction(r["expected_num"], r["expected_den"])

    for r in rows:
        assert r["minimum"] <= mean(r) <= r["maximum"]
        assert r["minimum"] <= r["observed"] <= r["maximum"]
        if r["seed"] == 1212:
            k = r["metric"].replace("_ppm", "_sum")
            assert source[k] == r["observed"]
        if r["seed"] == "average":
            matched = [
                v for v in rows if v["metric"] == r["metric"] and v["seed"] != "average"
            ]
            assert len(matched) == r["seeds"] == 3
            assert sum(v["observed"] for v in matched) == r["observed"]
            assert sum(map(mean, matched)) == mean(r)
            assert sum(v["maximum"] for v in matched) >= r["maximum"]
    primary = next(v for v in rows if v["seed"] == "average" and v["metric"] == "joint")
    (d,) = load("program_exchange_decision")
    assert d["tail_ppm"] == round(1e6 * (d["as_high"] + 1) / (d["permutations"] + 1))
    s = load("exchange_sensitivity")
    assert len(s) == primary["variable"] + 1
    assert s[-1]["omitted"] == 0 and s[-1]["exact_ppm"] == d["exact_ppm"]
    assert s[-1]["delta_micro"] == round(
        1000000 * (primary["observed"] - mean(primary)) / 3
    )
    assert all(
        abs(r["delta_micro"] + r["group_micro"] - s[-1]["delta_micro"]) <= 1 for r in s
    )
