"""End-to-end and fixed-pool accounting from the public aggregates."""

from tests.test_contact_image_tables import table


def test_seam_counts():
    scores = table("geometry", "method", "rule")
    moves = table("geometry_moves", "method", "rule", "base", "control", "metric")
    assert (len(scores), len(moves)) == (12, 70)
    for (m, k), r in scores.items():
        assert (
            sum(
                r[k]
                for k in (
                    "valid",
                    "generation_rejected",
                    "relation_rejected",
                    "solver_failed",
                )
            )
            == r["n"]
            == 112
        )
        assert (
            0
            <= r["exact_verified"]
            <= r["verified"]
            <= r["stable_cut"]
            <= r["complete"]
            <= r["valid"]
        )
        assert r["verified"] <= r["strict"] <= r["t2"] <= r["valid"]
        if k == "fixed":
            b = scores[m, "post"]
            assert r["matched"] == b["matched"] and r["complete"] == b["complete"]
            assert (
                r["over"] + r["fixed"] - r["harmed"]
                == b["over"] + b["fixed"] - b["harmed"]
            )
    for (m, k, n, j, metric), r in moves.items():
        assert r["higher"] + r["lower"] + r["tied"] == r["n"] == 112
        d = scores[m, k][metric] - scores[n, j][metric]
        if metric.endswith("_ppm"):
            assert abs(r["total"] - 112 * d) <= 112
        else:
            assert r["total"] == d
        if metric == "verified":
            assert d == r["higher"] - r["lower"]


def test_set_ranks():
    pools = table("continuation_pools", "support", "input", "method")
    original = table("continuation_scores", "support", "input", "method", "selection")
    q = table("set_ranks", "support", "input", "pool", "method")
    assert len(q) == 50
    for (s, a, p, m), r in q.items():
        base = q[s, a, p, "mean"]
        assert r["valid"] == base["valid"] and r["any_exact"] == base["any_exact"]
        assert r["exact"] == base["exact"] + r["gain"] - r["loss"]
        assert r["gain"] + r["loss"] <= r["changed"] <= r["valid"] <= r["n"]
        assert r["exact"] <= r["any_exact"] <= r["valid"]
        if s == "all":
            assert r["any_exact"] == pools[s, a, p]["any_exact"]
            for k in ("exact", "panels", "pairs", "valid", "shared", "f1_ppm"):
                assert base[k] == original[s, a, p, "mean"][k]
            if a == "internal":
                for k in (
                    "n",
                    "exact",
                    "any_exact",
                    "valid",
                    "changed",
                    "gain",
                    "loss",
                    "shared",
                ):
                    assert r[k] == q["seen", a, p, m][k] + q["unseen", a, p, m][k]
