import csv
from pathlib import Path

import pytest
from cross_prior_execution import combine
from trace_prior_residuals import split


@pytest.mark.parametrize(
    ("kind", "pred", "truth"), [("ease", 0.2, 0.18), ("gather", 1.2, 1.18)]
)
def test_same_sign(kind, pred, truth):
    a = split(kind, 120, 98, pred, truth)
    assert a["own_signed"] == pytest.approx(2)
    assert 0 < a["amount_signed"] < 3 and a["ref"] > 3
    assert a["stack"] == 1
    b = split(kind, 120, 102, pred, truth)
    assert b["stack"] == 0 and b["ref"] < 3


def test_ease_lower_bound():
    a = split("ease", 90, 95, 0.1, 0.05)
    assert a["ref"] == 5 and a["stack"] == 0


def test_cross_uses_own_constraints():
    g = {"verified": 1, "t2": 1, "full_rule": 0}
    r = {"verified": 0, "t2": 0, "full_rule": 1}
    assert combine(g, r, True)["joint"] == 1
    assert combine(r, g, True)["joint"] == 0
    assert combine(g, r, False)["joint"] == 0


def test_transition_totals():
    def read(name):
        with (Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")).open(
            encoding="utf8"
        ) as f:
            return list(csv.DictReader(f))

    z = read("prior_residuals")
    a = read("prior_cross")
    assert len(a) == 4
    for r in a:
        assert int(r["joint"]) == 64 + int(r["gain"]) - int(r["loss"])
        assert r["verified"] == ("76" if r["geometry"] == "emitted" else "72")
        assert r["full_rule"] == ("67" if r["report"] == "emitted" else "71")
    assert z[0]["original_geometry_joint"] == a[1]["joint"]
    assert z[-1]["stack"] == "8" and z[-1]["breaches"] == "9"
    out = read("prior_outcomes")
    assert sum(int(r["n"]) for r in out) == 6
    assert sum(int(r["n"]) for r in out if int(r["over"])) == int(z[-1]["ref_breach"])
