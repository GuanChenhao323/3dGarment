"""Reconcile frozen control, quantity diagnostics and signed paired differences."""

from tests.test_completed_tables import rows
from tests.test_contact_guidance_tables import index
from tests.test_planned_outcome_tables import partition


def test_disagreements():
    t = index("planned_rule_discordance", "method")
    p = index("planned_rule_controls_pairs", "support", "method", "control", "metric")
    contrasts = p["all", "program_predicted", "program_lookup", "verified"]
    for m, k in (("lookup", "lower"), ("predicted", "higher")):
        r = t[m,]
        assert r["n"] == contrasts[k] and r[m + "_bad"] == r[m + "_t1"] == 0
        assert r["only_ease_changed"] <= r["has_ease_change"] <= r["n"]
        assert (
            r["at_true_equal"] + r["at_true_gather"] + r["at_true_ease"]
            == r["predicted_bad"] + r["lookup_bad"]
        )
        assert r["lookup_joint"] <= r["lookup_full"] <= r["n"]
        assert r["predicted_joint"] <= r["predicted_full"] <= r["n"]


def test_endpoint_grades():
    name = "planned_ease_endpoint"
    t = index(name, "support", "method")
    prior = index("planned_rule_controls", "support", "method")
    assert len(t) == 24
    for tags in (
        ["changed", "unchanged"],
        ["seen", "unseen"],
        ["none", "modal", "other"],
    ):
        partition(t, "all", tags)
    for (tag, m), r in t.items():
        ref = t[tag, "predicted"]
        assert r["solver_failed"] + r["valid"] == r["n"]
        assert r["ease"] == ref["ease"] and r["source_um"] == ref["source_um"]
        assert r["used"] <= r["ease"]
        assert r["joint"] <= min(r["verified"], r["full_rule"], r["own"])
        assert r["verified"] <= r["strict"] <= min(r["complete"], r["t2"])
        if m == "endpoint":
            assert r["full_rule"] == ref["full_rule"]
            if tag == "unchanged":
                assert all(r[k] == v for k, v in ref.items() if k != "method")
        elif (tag, "program_" + m) in prior:
            fixed = prior[tag, "program_" + m]
            assert all(
                fixed[k] == v for k, v in r.items() if k in fixed and k != "method"
            )
            assert r["ease"] == fixed["ease_match"]
    pairs = rows(name + "_pairs")
    assert len(pairs) == 160
    for p in pairs:
        y = t[p["support"], "endpoint"]
        b = t[p["support"], p["control"]]
        k = p["metric"]
        delta = y[k] - b[k]
        n = p["n"]
        assert n == p["higher"] + p["lower"] + p["tied"] == y["n"]
        if k.endswith("_ppm"):
            assert abs(p["ppm"] - delta) <= 1
        else:
            if k not in ("used", "over", "error_um"):
                assert delta == p["higher"] - p["lower"]
            assert (
                abs(p["ppm"] - round(delta * (1e3 if k == "error_um" else 1e6) / n))
                <= 1
            )
