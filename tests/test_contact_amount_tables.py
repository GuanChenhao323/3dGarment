"""Reconcile intervention totals and transitions with the archived learned arm."""

from tests.test_completed_tables import rows

R = {(x["support"], x["method"]): x for x in rows("contact_amount_scores")}
METHODS = ("learned", "late", "early", "all_gathers", "declared")


def test_intervention_counts():
    assert len(R) == 45
    original = next(
        r
        for r in rows("role_amount_scores")
        if r["support"] == "all" and r["method"] == "learned"
    )
    assert all(
        R["all", "learned"][k] == v
        for k, v in original.items()
        if not k.startswith("raw_")
    )
    for (group, _), r in R.items():
        assert r["n"] == r["valid"] + r["generation_rejected"]
        assert sum(v for k, v in r.items() if k.startswith("first_")) == r["n"]
        assert r["verified"] == r["first_pass"] <= r["complete"]
        assert r["projection_um"] <= 10000
        assert r["target_bad"] <= r["target"] == R[group, "learned"]["target"]
    assert [R["all", m]["verified"] for m in METHODS] == [75, 87, 92, 107, 107]
    assert [R["aligned_exact", m]["verified"] for m in METHODS] == [0, 9, 12, 12, 12]
    for m, n in zip(METHODS, (19, 19, 28, 37, 37), strict=True):
        x = R["complete_other", m]
        assert x["lp_inside"] == n
        assert n + x["lp_outside"] + x["lp_infeasible"] == 39


def test_amount_transitions():
    for v in rows("contact_amount_moves"):
        a, b = [R[v["support"], v[t]] for t in ("method", "base")]
        assert v["higher"] + v["lower"] + v["tied"] == v["n"]
        if not v["metric"].endswith("_ppm"):
            assert (
                a[v["metric"]] - b[v["metric"]]
                == v["total"]
                == v["higher"] - v["lower"]
            )
        assert v["paired"] == a["valid"] == b["valid"]
        assert b["over"] - a["over"] == v["repaired"] - v["introduced"]
        assert (
            b["target_bad"] - a["target_bad"]
            == v["target_repaired"] - v["target_introduced"]
        )
