import csv
from fractions import Fraction
from pathlib import Path

import pytest
from exchange_peer_fields import restore
from peer_field_tables import METRICS, attribute, fixed
from program_peer_tables import FIELDS


def data(name):
    with Path(f"reports/{name}.csv").open(newline="") as f:
        return [
            {k: int(v) if v.removeprefix("-").isdigit() else v for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


def test_direction_and_value_independent():
    a, b = ["s", 0], ["s", 2]
    x = ["gather", a, b, 1.2]
    y = ["gather", b, a, 2]
    assert restore(x, y, 0) == restore(x, y, 1) == y
    assert restore(x, y, 2) == ["gather", a, b, 2]
    assert restore(x, y, 4) == ["gather", b, a, 1.2]
    assert restore(x, y, 6) == restore(x, y, 7) == x
    eq = ["seam_equal", a, b]
    for i in range(8):
        assert restore(eq, y, i) == (eq if i & 1 else y)
    with pytest.raises(ValueError):
        restore(x, ["seam_equal", a, ["s", 1]], 0)


def test_symmetric_attribution():
    assert attribute([0] * 7 + [1]) == [Fraction(1, 3)] * 3
    assert attribute([int(bool(i & 2)) - int(bool(i & 4)) for i in range(8)]) == [
        0,
        1,
        -1,
    ]
    assert attribute([int((i & 5) == 5) for i in range(8)]) == [
        Fraction(1, 2),
        0,
        Fraction(1, 2),
    ]


def test_fixed_choice():
    def row(i, v):
        return {
            "rank": i,
            "choices": {str(3 - i): ["other"]},
            "scores": {
                k: dict.fromkeys(("full_rule", "joint", "verified", "t2"), x)
                for k, x in (("emitted", 1), ("other", v))
            },
        }

    assert all(
        r["lost"] == 1 and r["better"] == 1 and r["covered"] == 0
        for r in fixed([[row(1, 0), row(2, 0)]])
    )
    assert all(
        r["lost"] == 0 and r["better"] == 0 and r["covered"] == 1
        for r in fixed([[row(1, 0), row(2, 1)]])
    )


def test_original_and_exchange_totals():
    by = {(r["support"], r["method"]): r for r in data("program_peer_scores")}
    prev = {r["method"]: r for r in data("paired8_lookup_scores")}
    for m in ("equal", "emitted", "procedure"):
        for k in FIELDS:
            assert by["all", m][k] == prev["program_" + m][k] * (
                1 if k.endswith("_ppm") else 1000000
            )
    for m in ("equal", "emitted", "procedure", "peer"):
        for tag, subs in (
            ("all", ["repeat", "singleton", "rejected"]),
            ("repeat", ["variable", "invariant"]),
            ("variable", ["complete", "incomplete"]),
        ):
            a = by[tag, m]
            assert sum(by[t, m]["n"] for t in subs) == a["n"]
            for k in FIELDS:
                if not k.endswith("_ppm"):
                    assert abs(sum(by[t, m][k] for t in subs) - a[k]) <= 1
    for r in data("program_peer_changes"):
        a, b = [by[r["support"], m] for m in ("emitted", "peer")]
        assert (
            abs(
                (a[r["metric"]] - b[r["metric"]])
                - (r["higher_micro"] - r["lower_micro"])
            )
            <= 1
        )


def test_component_tables():
    rows = {r["mask"]: r for r in data("peer_field_scores")}
    assert set(rows) == set(range(8))
    prev = {
        r["method"]: r for r in data("program_peer_scores") if r["support"] == "all"
    }
    for mask, m in ((0, "peer"), (7, "emitted")):
        assert all(rows[mask][k] == prev[m][k] for k in METRICS)
    for r in data("peer_field_effects"):
        k = r["metric"]
        assert abs(rows[7][k] - rows[0][k] - r["total"]) <= 1
        assert abs(sum(r[j] for j in ("type", "side", "amount")) - r["total"]) <= 2
        assert r["higher_keys"] + r["lower_keys"] <= 39
    repeated = {
        r["method"]: r for r in data("program_peer_scores") if r["support"] == "repeat"
    }
    for r in data("peer_field_constants"):
        assert r["own"] * 1000000 == repeated["emitted"][r["metric"]]
        assert r["covered"] <= r["has_hit"] <= r["groups"]
        assert r["best"] >= r["own"] - r["lost"]
        assert r["worst"] <= r["best"]
    a = data("program_peer_conflicts")[0]
    b = data("peer_field_conflicts")[0]
    assert a["conflict"] == b["pairs"]
    assert a["full_rule"] == b["emitted_correct"] == b["procedure_correct"] == 0
