from tests.test_contact_guidance_tables import index


def test_support():
    q = index("bundles_support_scores", "support")
    for r in q.values():
        assert (
            r["vector"]
            <= r["vector_site"]
            <= r["stream"]
            <= r["local"]
            <= r["hybrid"]
            <= r["n"]
        )
        assert r["vector_site"] <= r["available"] <= r["n"]
        assert (
            r["unsupported_other"] <= r["unsupported_requests"] <= r["failed_requests"]
        )
        assert r["model"] <= r["hybrid"]
    for k in q["roles",]:
        if k == "support":
            continue
        assert q["roles",][k] == q["passed",][k] + q["failed",][k]
        assert q["failed",][k] == q["remaining",][k] + q["other",][k]
    assert q["roles",]["n"] == 104 and q["roles",]["model"] == 61


def test_partition_and_paired_effects():
    orig = index("bundles_claims_scores", "support", "method")
    for source, n in (("pinned", 7), ("ranked", 5)):
        data = index("bundles_" + source + "_scores", "support", "method")
        assert len(data) == n * 3
        for (tag, m), r in data.items():
            prior = orig[tag, "predicted"]
            for k in (
                "complete",
                "n",
                "all_target",
                "all_match",
                "gather_target",
                "ease_target",
            ):
                assert r[k] == prior[k]
            assert r["full_side"] == orig.get((tag, m), prior)["full_side"]
            assert r["full_rule"] == r["pass_all"]
            assert r["full_side"] == sum(
                r[k]
                for k in (
                    "pass_all",
                    "only_ease",
                    "only_modal",
                    "only_other",
                    "ease_modal",
                    "ease_other",
                    "modal_other",
                    "all_types",
                )
            )
            assert r["changed"] <= r["updates"]
            if source == "pinned":
                assert r["updates"] == sum(
                    r["from_" + t] for t in ("mixed", "majority", "unanimous", "sparse")
                )
            if (tag, m) in orig:
                for k in ("full_rule", "all_three", "other_gather_three"):
                    assert orig[tag, m][k] == r[k]
        pairs = index(
            "bundles_" + source + "_pairs", "support", "method", "control", "metric"
        )
        for (tag, a, b, k), r in pairs.items():
            delta = (
                data[tag, a][k]
                - (data[tag, b] if (tag, b) in data else orig[tag, b])[k]
            )
            assert r["n"] == r["higher"] + r["lower"] + r["tied"]
            assert r["ppm"] == round(delta * 1e6 / r["n"])
            if k == "full_rule":
                assert delta == r["higher"] - r["lower"]
            else:
                assert r["p_ppm"] == ""


def test_disjoint_edits():
    q = index("bundles_ranked_scores", "support", "method")
    orig = index("bundles_claims_scores", "support", "method")
    for s in ("all", "new_graph", "unseen"):
        for k in (
            "all_three",
            "ease_three",
            "gather_three",
            "other_gather_three",
            "updates",
        ):
            assert (
                q[s, "ranked"][k] + orig[s, "predicted"].get(k, 0)
                == q[s, "ease_only"][k] + q[s, "gather_only"][k]
            )
