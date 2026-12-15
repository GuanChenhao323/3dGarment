"""Check public paired comparisons without access to the private drawings."""

from tests.test_contact_guidance_tables import index

SIZES = {"all": 388, "unseen": 76, "new_graph": 34}


def test_message_comparisons():
    shared = {}
    for name, arms, contrasts in (("messages", 18, 23), ("message_controls", 17, 9)):
        prefix = "bundles_" + name
        scores = index(prefix + "_scores", "support", "method")
        pairs = index(prefix + "_pairs", "support", "method", "control", "metric")
        assert len(scores) == len(SIZES) * arms
        assert len(pairs) == len(SIZES) * contrasts * 8
        for (tag, method), r in scores.items():
            assert (
                SIZES[tag]
                == r["n"]
                == sum(
                    r[k]
                    for k in (
                        "valid",
                        "generation_rejected",
                        "relation_rejected",
                        "solver_failed",
                    )
                )
            )
            assert (
                r["joint"]
                <= r["verified"]
                <= r["strict"]
                <= min(r["complete"], r["t2"])
            )
            assert r["joint"] <= min(r["full_rule"], r["own"])
            if method.startswith("program_") or method == "plain_equal":
                assert shared.setdefault((tag, method), r) == r
        for (tag, method, control, metric), p in pairs.items():
            assert p["higher"] + p["lower"] + p["tied"] == p["n"] == SIZES[tag]
            delta = scores[tag, method][metric] - scores[tag, control][metric]
            if metric.endswith("_ppm"):
                assert abs(delta - p["ppm"]) <= 1
                assert p["p_ppm"] == ""
            else:
                assert delta == p["higher"] - p["lower"]
                assert round(1e6 * delta / p["n"]) == p["ppm"]
    assert len(shared) == 7 * len(SIZES)
