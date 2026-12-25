"""Check the whole-garment curve experiment and paired counts."""

import csv
from pathlib import Path


def read(name):
    with (Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")).open(
        encoding="ascii"
    ) as f:
        return [
            {
                k: v
                if k
                in (
                    "group",
                    "support",
                    "mode",
                    "bank",
                    "metric",
                    "against",
                    "arm",
                    "control",
                    "priority",
                    "kind",
                    "reader",
                    "map",
                    "subset",
                )
                else int(v)
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
        ]


def test_cohorts_and_unchanged_roles():
    curves = {r["group"]: r for r in read("garment_curve_scores")}
    assert len(curves) == 5
    for group, n in zip(
        ("all", "gathers", "separated", "unseen", "novel"),
        (500, 338, 296, 111, 42),
        strict=True,
    ):
        assert curves[group]["n"] == n
        for k in ("original", "edge", "hidden", "shuffle", "garment"):
            assert 0 <= curves[group][k] <= n
            assert curves["all"][k] - curves["gathers"][k] == 116
    for r in read("paired_role_scores"):
        if r["arm"] == "original" and r["group"] in curves:
            assert curves[r["group"]]["original"] == r["amounts"]
    seq = read("garment_curve_pairs")
    assert len({(r["group"], r["control"]) for r in seq}) == len(seq) == 20
    for r in seq:
        group = curves[r["group"]]
        total = group["garment"] - group[r["control"]]
        assert r["gain"] - r["loss"] == total
        assert r["delta"] == round(1000000 * total / group["n"])
        assert r["gain"] <= group["garment"] and r["loss"] <= group[r["control"]]
        assert r["plans"] <= group["n"] and r["lo"] <= r["hi"]
    d = curves["separated"]
    gate = read("garment_curve_gate")[0]
    assert gate["gain"] == int(d["garment"] >= d["original"] + 5)
    assert gate["controls"] == int(
        d["garment"] > max(d[k] for k in ("edge", "hidden", "shuffle"))
    )
    assert gate["total"] == int(curves["all"]["garment"] >= curves["all"]["original"])
    assert gate["advance"] == gate["gain"] * gate["controls"] * gate["total"] == 0


def test_error_control_and_feasibility():
    gate = read("garment_curve_gate")[0]
    bound = read("amount_order_bounds")[0]
    assert bound["reader"] == "original" and gate["monotone"] == bound["private"]
    assert 7 <= gate["witnesses"] <= gate["monotone"]
    a = read("panel_amount_errors")[0]
    errors = read("garment_curve_errors")
    assert len(errors) == 5
    for r in errors:
        assert r["designs"] == a["designs"] == bound["directed"]
        assert r["n"] == a["requests"] and 0 <= r["hit"] <= r["n"]
        if r["arm"] == "original":
            assert (r["hit"], r["error_um"]) == (a["hits"], a["mean_um"])
