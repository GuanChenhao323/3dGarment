from tests.test_completed_tables import rows


def test_fixed_reference_transitions():
    v = {(r["support"], r["stage"]): r for r in rows("endpoint_pinned")}
    levels = ("excluded", "compatible", "conflict", "unknown")
    for (tag, stage), r in v.items():
        assert r["complete"] + r["incomplete"] + r["rejected"] == r["n"]
        assert sum(r[k] for k in levels) == r["complete"]
        assert r["conflict"] == r["pair_explained"] <= r["any_pair_issue"]
        assert max(r["reference_excluded"], r["predicted_excluded"]) <= r["excluded"]
        assert r["direction_seams"] == 0
        assert r["type_designs"] + r["amount_designs"] == r["conflict"]
        if tag == "all":
            for k in (*levels, "complete", "complete_after", "same_ops"):
                assert r[k] == sum(v[j, stage][k] for j in ("same_ops", "changed_ops"))
    for tag in ("all", "same_ops", "changed_ops"):
        seq = [x for x in rows("endpoint_transitions") if x["support"] == tag]
        assert len(seq) == 4
        for x in seq:
            assert sum(x[k] for k in levels) == x["n"] == v[tag, "free"][x["stage"]]
        for k in levels:
            assert sum(x[k] for x in seq) == v[tag, "closed"][k]
    assert v["all", "free"]["complete"] == 122


def test_drawn_requests_replay():
    names = {
        "equal": "free_equal",
        "original": "free_original",
        "closed": "closed_original",
    }
    prev = {(r["support"], r["method"]): r for r in rows("paired_amount_groups")}
    prev.update(
        {(r["support"], r["method"]): r for r in rows("paired_amount_constant")}
    )
    for r in rows("drawn_requests"):
        old = prev[r["support"], names.get(r["method"], r["method"])]
        assert r["self_joint"] <= min(r["joint"], r["self_verified"])
        assert r["self_verified"] <= min(r["self_complete"], r["verified"])
        assert r["self_complete"] <= r["self"] <= r["valid"] <= r["n"]
        assert r["own_equal_over"] + r["own_gathers_over"] == r["own_over"]
        assert r["pinned_both"] <= min(r["pinned_directed"], r["self"])
        for k in ("complete", "verified", "joint", "n"):
            assert r[k] == old[k]
    for tag in ("all", "seen", "unseen"):
        data = [r for r in rows("drawn_incidence") if r["support"] == tag]
        assert sum(r["n"] for r in data) == prev[tag, "free_original"]["n"]
        assert all(r["beam_graph"] <= r["beam_count"] <= r["n"] for r in data)


def test_decoding_reconciles_with_prior_and_paired_counts():
    plans = {(x["support"], x["stage"]): x for x in rows("count_reserve_structures")}
    grades = {
        (x["support"], x["stage"], x["method"]): x for x in rows("count_reserve_scores")
    }
    prior = {(x["support"], x["method"]): x for x in rows("drawn_requests")}
    for (t, policy, m), r in grades.items():
        s = plans[t, policy]
        assert r["n"] == s["n"] == s["drawn"] + r["generation_rejected"]
        assert r["complete"] <= s["graph"] <= s["count"] <= s["beam_count"] <= s["n"]
        assert s["graph"] <= s["beam_graph"] <= s["beam_count"]
        name = {"post": "equal", "fixed": "original", "learned": "closed"}.get(m)
        if policy == "original" and t != "changed" and name:
            for k in ("self", "self_verified", "complete", "verified"):
                assert r[k] == prior[t, name][k]
    for r in rows("count_reserve_pairs"):
        tag, m, k = r["support"], r["method"], r["metric"]
        a, b = [
            plans[tag, p] if m == "levels" else grades[tag, p, m]
            for p in ("original", "reserve")
        ]
        assert a[k] + r["gain"] == b[k] + r["loss"]
        assert r["gain"] + r["loss"] <= r["n"]
        if tag == "all" and m != "levels":
            assert r["gain"] + r["loss"] <= plans["changed", "original"]["n"]


def test_agreement_with_contact_audit():
    prior = rows("beam_contact_coverage")[0]
    current = rows("count_reserve_structures")[0]
    for x, y in (
        ("beam_graph", "best_contacts"),
        ("beam_count", "best_count"),
        ("count", "selected_count"),
        ("graph", "selected_contacts"),
        ("signed", "selected_signed"),
        ("unsigned", "selected_unsigned"),
    ):
        assert current[x] == prior[y]


def test_figure_matches_public_csv():
    import xml.etree.ElementTree as ET
    from pathlib import Path

    from scripts.plot_request_execution import plot

    path = Path(__file__).resolve().parents[1] / "paper/request_execution.svg"
    assert path.read_text(encoding="utf8") == plot()
    ET.fromstring(plot())
