from tests.test_bundle_graph_search_tables import paired
from tests.test_contact_guidance_tables import index


def test_independent_draft_instructions():
    data = index("draft_edges_scores", "support", "method")
    assert len(data) == 27
    for (tag, m), r in data.items():
        control = data[tag, m.split("_")[0] + "_procedure"]
        for k in ("n", "match", "complete", "unknown_slot", "unsupported", "rejected"):
            assert r[k] == control[k]
        assert r["full_rule"] <= r["full_side"] <= r["complete"] <= r["n"]
        assert (
            r["other"]
            <= r["gather"]
            <= r["correct"]
            <= r["side"]
            <= r["kind"]
            <= r["match"]
        )
        if tag == "all":
            assert r["n"] == 388
            assert all(
                v == data["supported", m][k] + data["unsupported", m][k]
                for k, v in r.items()
                if type(v) == int
            )
        if tag == "unsupported" and not m.endswith(("_emitted", "_procedure")):
            assert r["rejected"] + r["abstain"] == r["n"]
            assert r["correct"] == 0
    paired("draft_edges_pairs", data, 42)
