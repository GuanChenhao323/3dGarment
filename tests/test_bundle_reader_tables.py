"""Keep instruction recovery distinct from geometric verification."""

from tests.test_completed_tables import rows
from tests.test_contact_guidance_tables import index


def test_reader_counts():
    v = index("bundles_claims_scores", "support", "method")
    assert len(v) == 15
    for (s, m), r in v.items():
        assert r["n"] == {"all": 388, "unseen": 76, "new_graph": 34}[s]
        assert (
            r["full_exact"]
            <= r["full_rule"]
            <= r["full_side"]
            <= r["complete"]
            <= r["n"]
        )
        for k in (
            "all_target",
            "all_match",
            "all_pred",
            "complete",
            "ease_target",
            "gather_target",
            "other_gather_target",
        ):
            assert r[k] == v[s, "predicted"][k]
        for k in ("all", "ease", "gather", "other_gather"):
            assert (
                r[k + "_exact"]
                <= r[k + "_three"]
                <= r[k + "_side"]
                <= r[k + "_match"]
                <= r[k + "_target"]
            )
    for r in rows("bundles_roles_counts"):
        t = v["all", r["method"]]
        assert r["n"] == r["valid"] == 388
        assert r["ease"] == t["ease_pred"]
        assert r["gather"] == t["gather_pred"]
        assert r["requests"] == t["all_pred"] == r["equal"] + r["ease"] + r["gather"]
    for s in ("all", "unseen", "new_graph"):
        assert v[s, "lookup"]["ease_pred"] == 0
    assert v["all", "predicted"]["all_target"] == 11013


def test_claims_pairing():
    v = index("bundles_claims_scores", "support", "method")
    p = index("bundles_claims_pairs", "support", "method", "control", "metric")
    assert len(p) == 72
    for (s, a, b, k), r in p.items():
        assert r["n"] == r["higher"] + r["lower"] + r["tied"] == v[s, a]["n"]
        diff = v[s, a][k] - v[s, b][k]
        assert r["ppm"] == round(diff * 1e6 / r["n"])
        if k.startswith("full_"):
            assert diff == r["higher"] - r["lower"]
        else:
            assert r["p_ppm"] == ""


def test_panel_and_boundary_replay():
    audit = index("bundles_audit_scores", "support", "method")
    for r in rows("bundles_correspondence_scores"):
        assert r["n"] == audit[r["support"], "joint"]["named_exact"]
        assert r["different_panel"] <= r["n"]
        assert r["ordinal_complete"] == r["n"]
        assert r["ordinal_match"] == r["requests"]
        for k in ("geometry", "named", "cyclic"):
            assert 0 <= r[k + "_complete"] <= r["n"]
            assert 0 <= r[k + "_match"] <= r["requests"]
        if r["support"] == "new_graph":
            assert (
                r["n"],
                r["requests"],
                r["geometry_match"],
                r["named_match"],
                r["cyclic_match"],
            ) == (2, 104, 60, 101, 104)
