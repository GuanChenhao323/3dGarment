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
