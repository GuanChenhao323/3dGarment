from tests.test_completed_tables import rows
from tests.test_contact_guidance_tables import index


def test_execution_matches_frozen_amounts_and_paired_counts():
    scores = index("draft_execution_scores", "method")
    amounts = index("draft_amounts_scores", "method")
    assert len(scores) == 9
    for (k,), v in scores.items():
        assert (
            v["n"]
            == 388
            == sum(
                v[f]
                for f in (
                    "generation_rejected",
                    "relation_rejected",
                    "solver_failed",
                    "no_match",
                    "ok",
                )
            )
        )
        assert v["joint"] <= v["verified"] <= v["strict"] <= v["t2"] <= v["ok"]
        assert v["joint"] <= v["full_rule"] <= v["complete"] <= v["n"]
        if (k,) in amounts:
            for f in ("correct", "gather", "other", "full_rule", "complete"):
                assert v[f] == amounts[k,][f]
    contrasts = index("draft_execution_pairs", "method", "control", "metric")
    assert len(contrasts) == 56
    for (a, b, k), r in contrasts.items():
        assert r["higher"] + r["lower"] + r["tied"] == r["n"] == 388
        diff = scores[a,][k] - scores[b,][k]
        if not k.endswith("_ppm"):
            assert diff == r["higher"] - r["lower"]
            diff = diff * 1e6 / 388
        assert abs(diff - r["ppm"]) <= 1


def test_original_ease_failures_and_privileged_substitutions():
    e = index("draft_ease_scores", "support", "method")
    s = index("draft_ease_limit_scores", "support", "method")
    assert len(s) == 12
    for (tag, m), v in s.items():
        assert (
            v["n"] == v["eligible"] == {"all": 16, "complete": 11, "incomplete": 5}[tag]
        )
        if tag == "all":
            for f, x in v.items():
                if type(x) == int:
                    assert x == s["complete", m][f] + s["incomplete", m][f]
        assert v["whole"] <= v["reached"] <= v["executed"]
        assert v["reached"] - s[tag, v["control"]]["reached"] == v["gain"] - v["loss"]
    for f, x in e["outside", "mixed"].items():
        if type(x) == int:
            assert s["all", "mixed"][f] == x


def test_trace_counts():
    trials = rows("draft_ease_xpbd_scores")
    assert len(trials) == 3
    for v in trials:
        assert v["converged"] <= v["simulated"] <= v["present"] <= v["n"] == 3
        for f in ("start_collision", "end_collision", "large_drop"):
            assert v[f] <= v["simulated"]


def test_recovered_sets_partition_results():
    g = index("draft_recovery_scores", "method", "bucket")
    scores = index("draft_execution_scores", "method")
    assert len(g) == 16
    for (m, b), r in g.items():
        assert r["n"] == r["same_vertices"] + r["changed_vertices"] + r["rejected"]
        for f in ("t2", "verified", "joint"):
            assert r["n"] == sum(
                r[f + "_" + v] for v in ("gain", "loss", "both", "neither")
            )
        if b == "both":
            a = m.split("_")[0] + "_mixed"
            parts = [x for (key, _), x in g.items() if key == m]
            assert sum(x["n"] for x in parts) == 388
            assert g[m, "gained"]["n"] + r["n"] == scores[a,]["full_rule"]
            assert g[m, "lost"]["n"] + r["n"] == scores[m,]["full_rule"]
            for f in ("t2", "verified", "joint"):
                for arm, t in ((a, "gain"), (m, "loss")):
                    assert (
                        sum(x[f + "_" + t] + x[f + "_both"] for x in parts)
                        == scores[arm,][f]
                    )
