import csv
from pathlib import Path

import pytest
from program_balance_tables import pass_gate
from trace_balance_closure import attribution, transitions


def links(values):
    return [{"gt": v, "stitch": i} for i, v in enumerate(values)]


def read(stem):
    with (
        Path(__file__).resolve().parents[1]
        / "reports"
        / ("balance_closure_" + stem + ".csv")
    ).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_stable_link_is_same_test():
    base = {"links": links([1])}
    proof = {"links": links([1]), "fixed": ["k"], "valid": []}
    with pytest.raises(ValueError, match="Stable"):
        attribution(["k"], base, proof, {"fixed_hit": 1, "hit": 0})


def test_lost_vs_replaced():
    keys = list("abcdef")
    base = {"links": links([1, 2, None, 4, 5, 6])}
    proof = {
        "links": links([None, 3, 2, 1, 6, 5]),
        "fixed": list("abef"),
        "valid": list("cdef"),
    }
    result = attribution(keys, base, proof, {"fixed_hit": 4, "hit": 4})
    assert result == {
        "lost_address": 1,
        "lost_replaced": 1,
        "new_address": 1,
        "new_replaced": 1,
        "kept_replaced": 2,
        "retained": 0,
    }


def test_hits_can_change_before_rematching():
    base = {
        "items": [
            {
                "key": k,
                "kind": "ease",
                "correct": int(k == "a"),
                "scores": {"m": {"hit": int(k in "ab")}},
            }
            for k in "abcd"
        ]
    }
    z = transitions(
        base, "m", {"fixed": ["b", "c"]}, {"fixed_loss": 1, "fixed_gain": 1}
    )
    assert (
        z["all"]
        == z["ease"]
        == {
            "lost": 1,
            "lost_correct": 1,
            "lost_wrong": 0,
            "both": 1,
            "new": 1,
            "neither": 1,
        }
    )


def test_published_route():
    by = {
        r["method"]: {k: int(v) for k, v in r.items() if k != "method"}
        for r in read("scores")
    }
    direct = {r["method"]: r for r in read("map")}
    for m, row in by.items():
        assert (
            row["sample_hit"] + row["fixed_gain"] - row["fixed_loss"]
            == row["fixed_hit"]
        )
        assert (
            row["generation_rejected"] + row["construction_failed"] + row["ok"] == 500
        )
        assert row["joint"] <= row["clean"] <= row["full"] <= row["complete"]
        assert row["max_um"] <= 40000
        d = direct[m]
        assert row["hit"] - row["fixed_hit"] == int(d["new_address"]) + int(
            d["new_replaced"]
        ) - int(d["lost_address"]) - int(d["lost_replaced"])
        z = [r for r in read("seams") if r["method"] == m]
        for k in ("lost", "new", "both", "neither", "lost_correct", "lost_wrong"):
            assert int(z[0][k]) == sum(int(r[k]) for r in z[1:])
    for r in read("gate"):
        assert int(r["advance"]) == pass_gate(by[r["method"]], by)
    for r in read("steps"):
        assert int(r["after"]) == int(r["before"]) + int(r["gain"]) - int(r["loss"])
    for r in read("pairs"):
        a, b = by[r["method"]], by[r["control"]]
        assert a[r["metric"]] - b[r["metric"]] == int(r["difference"])
