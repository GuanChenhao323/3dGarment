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


def test_composed_amounts_leave_role_decisions_fixed():
    mix = index("draft_amounts_scores", "support", "method")
    prior = index("draft_edges_scores", "support", "method")
    assert len(mix) == 12
    for (tag, m), r in mix.items():
        arm, k = m.split("_")
        base = mix[tag, arm + "_reader"]
        assert (
            r["n"] == 388
            and r["match"] == base["match"]
            and r["complete"] == base["complete"]
        )
        assert r["other"] <= r["gather"] <= r["correct"] <= r["match"]
        assert r["full_rule"] <= r["full_side"] <= r["complete"]
        if k != "procedure":
            assert r["full_side"] == base["full_side"]
        if k == "reader":
            assert not r["changed"]
            for f in ("match", "correct", "gather", "other", "full_rule", "full_side"):
                assert (
                    r[f]
                    == prior["supported", arm + "_program"][f]
                    + prior["unsupported", arm + "_procedure"][f]
                )
        if k == "procedure":
            for f in ("match", "correct", "gather", "other", "full_rule", "full_side"):
                assert r[f] == prior["all", m][f]
        if k == "mixed":
            ease = mix[tag, arm + "_ease"]
            floor = mix[tag, arm + "_floor"]
            for f in ("changed", "correct", "ease", "gather", "other"):
                assert r[f] + base[f] == ease[f] + floor[f]
    paired("draft_amounts_pairs", mix, 16)
