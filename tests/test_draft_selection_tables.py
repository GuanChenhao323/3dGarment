from tests.test_bundle_graph_search_tables import paired
from tests.test_contact_guidance_tables import index


def test_support_and_unchanged_fallback():
    s = index("draft_selection_scores", "support", "method")
    prior = index("bundles_graph_search_scores", "support", "method")
    assert len(s) == 39
    for (tag, m), r in s.items():
        assert r["n"] == s[tag, "joint"]["n"] == prior[tag, "joint"]["n"]
        assert r["exact"] <= r["collapsed"] <= r["incidence"] <= r["both"] <= r["n"]
        for k in ("exact", "collapsed", "incidence", "both"):
            assert abs(r[k] - prior[tag, "joint"][k]) <= r["changed"]
            if m != "joint":
                assert r[k] <= prior[tag, m.split("_")[0] + "_top4"][k]
    paired("draft_selection_pairs", s, 96)


def test_selected_drawings():
    a = index("draft_selection_draw_scores", "support", "method")
    plans = index("draft_selection_scores", "support", "method")
    base = index("bundles_graph_check_scores", "support", "method", "policy")
    assert set(a) == set(plans)
    for (tag, m), v in a.items():
        assert all(v[k] == x for k, x in plans[tag, m].items())
        assert v["joint"] <= v["verified"] <= v["complete"] <= v["n"]
        assert v["joint"] <= v["full_rule"] <= v["complete"]
        assert v["exact_verified"] <= v["exact_complete"] <= v["exact"]
        for k in (
            "complete",
            "exact_complete",
            "verified",
            "exact_verified",
            "full_rule",
            "joint",
        ):
            assert abs(v[k] - base[tag, "joint", "program"][k]) <= v["changed"]
            if m != "joint":
                assert v[k] <= base[tag, m.split("_")[0] + "_any", "program"][k]
    paired("draft_selection_draw_pairs", a, 144)
