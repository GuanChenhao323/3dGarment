from tests.test_plan_evidence_tables import SIZES, crosscheck, read


def test_fixed_plan_pool():
    results = crosscheck("bounded_centers")
    tops = {
        r["support"]: r for r in read("conditional_scores") if r["method"] == "joint"
    }
    pool = read("curve_pool")
    assert len(pool) == len(SIZES)
    assert {r["support"] for r in pool} == set(SIZES)
    for r in pool:
        t = r["support"]
        a = tops[t]
        assert r["n"] == SIZES[t] == a["n"]
        assert r["wrong_stitch_count"] == a["n"] - a["stitches"]
        assert r["other_count"] == a["stitches"] - a["both"]
        assert r["wrong_graph"] == a["both"] - a["incidence"]
        assert a["incidence"] == r["unmatched"] + r["any_complete"]
        assert r["any_complete"] == r["no_kind"] + r["no_value_or_side"] + r["any_rule"]
        full = r["any_rule"] - r["no_verification"]
        assert (
            full
            == r["no_self"] + r["any_joint"]
            == r["any_verified"] - r["verified_without_rule"]
        )
        assert (
            0
            <= r["split_only"]
            <= min(r["no_verification"], r["verified_without_rule"])
        )
        for k in ("verified", "joint", "complete", "exact_joint", "full_rule"):
            v = [s[k] for (tag, _), s in results.items() if tag == t]
            assert (
                max(v)
                <= r["any_" + k.removeprefix("full_")]
                <= min(sum(v), a["incidence"])
            )
            if "free_" + k in r:
                assert results[t, "free"][k] == r["free_" + k]
            if "all_" + k in r:
                assert 0 <= r["all_" + k] <= min(v)
        if t == "new_graph":
            assert (r["wrong_stitch_count"], r["unmatched"], r["any_complete"]) == (
                27,
                3,
                0,
            )
