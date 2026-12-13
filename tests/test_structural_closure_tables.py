"""Check denominators, matched baselines, gain intersections and paired summaries."""

from tests.test_completed_tables import rows, table


def test_unchanged_scores_and_roles():
    z = table("structural_closure", 42)
    g = table("geometry_controls_500", 48)
    for key, r in z.items():
        tag, m, _ = key
        if m in ("post", "equal", "separate"):
            assert r == g[key]
        assert r["valid"] + r["generation_rejected"] == r["n"]
        assert r["verified"] <= r["strict"] <= r["t2"] <= r["valid"]
        assert r["nonmodal_hit"] <= r["nonmodal"]
        parent = g[tag, "equal", ""]
        for col in ("n", "valid", "pinned", "nonmodal"):
            assert r[col] == parent[col]
        if m.endswith("_fixed"):
            source = z[tag, m.removesuffix("_fixed"), ""]
            for col in ("donor", "fp", "fn", "predicted"):
                assert source[col] == r[col]


def test_overlap_and_signs():
    z = table("structural_closure", 42)
    gains = rows("structural_overlap")
    assert len(gains) == 126
    for r in gains:
        tag, k, m = r["support"], r["metric"], r["method"]
        assert z[tag, "equal", ""][k] == r["base"]
        assert (
            z[tag, "separate", ""][k]
            == r["learned"]
            == r["base"] + r["learned_gain"] - r["learned_loss"]
        )
        assert z[tag, m, ""][k] == r["selected"] == r["base"] + r["gain"] - r["loss"]
        for j in ("gain", "loss"):
            assert r["common_" + j] <= min(r[j], r["learned_" + j])
    pairs = rows("structural_closure_pairs")
    assert len(pairs) == 252
    for p in pairs:
        tag, k, m, n = p["support"], p["metric"], p["method"], p["n"]
        assert p["higher"] + p["lower"] + p["tied"] == n
        delta = z[tag, m, ""][k] - z[tag, p["control"], ""][k]
        if k.endswith("_ppm"):
            assert abs(delta - p["ppm"]) <= 1
        else:
            assert abs(1e6 * delta / n - p["ppm"]) <= 0.501
        if m == "separate" and k in ("verified", "t2", "exact_verified"):
            (r,) = [
                r
                for r in gains
                if (r["support"], r["metric"], r["method"]) == (tag, k, p["control"])
            ]
            assert (
                p["higher"]
                == r["learned_gain"] - r["common_gain"] + r["loss"] - r["common_loss"]
            )
            assert (
                p["lower"]
                == r["gain"] - r["common_gain"] + r["learned_loss"] - r["common_loss"]
            )
