"""Reconcile blind and diagnostic arms using only public counts."""

from tests.test_completed_tables import rows


def test_same_garments():
    scores = rows("beam_lookup_scores")
    index = {(r["support"], r["method"]): r for r in scores}
    assert len(index) == len(scores)
    for r in rows("contact_geometry"):
        if r["method"] == "beam" and r["rule"] in ("post", "fixed"):
            v = index["all", r["rule"]]
            assert all(v[k] == x for k, x in r.items() if k not in ("method", "rule"))
    for (s, m), r in index.items():
        assert r["n"] == sum(v for k, v in r.items() if k.startswith("first_"))
        assert r["first_pass"] == r["verified"]
        assert (
            r["n"]
            == r["valid"]
            + r["generation_rejected"]
            + r["solver_failed"]
            + r["relation_rejected"]
        )
        if m == "declared":
            assert (
                r["first_residual"]
                == r["lp_inside"] + r["lp_outside"] + r["lp_infeasible"]
            )
        for k in ("fixed", "post", "backoff"):
            assert (
                r["verified"] - index[s, k]["verified"]
                == r["gain_" + k] - r["loss_" + k]
            )
        if s == "all":
            assert r["n"] == 112
            assert r["matched"] == 1810
            assert r["n"] == sum(index[t, m]["n"] for t in ("seen", "unseen"))
            assert r["complete"] == sum(
                index[t, m]["n"]
                for t in ("with_other", "with_modal_only", "without_gather")
                if (t, m) in index
            )


def test_same_seams():
    scores = {(r["support"], r["method"]): r for r in rows("beam_lookup_scores")}
    moves = rows("beam_lookup_moves")
    for s, m, b in {(r["support"], r["method"], r["base"]) for r in moves}:
        v = [r for r in moves if (r["support"], r["method"], r["base"]) == (s, m, b)]
        assert len(v) == 4
        assert sum(r["matched"] for r in v) == scores[s, m]["matched"]
        for r in v:
            assert r["missing"] == 0
            assert (
                r["matched"]
                == r["repaired"] + r["introduced"] + r["both_bad"] + r["both_ok"]
            )
        assert scores[s, m]["over"] == sum(r["introduced"] + r["both_bad"] for r in v)
        assert scores[s, b]["over"] == sum(r["repaired"] + r["both_bad"] for r in v)


def test_motion_limits():
    limits = {r["support"]: r for r in rows("beam_lookup_limits")}
    z = next(
        r
        for r in rows("beam_lookup_scores")
        if r["support"] == "all" and r["method"] == "declared"
    )
    assert sum(r["n"] for r in limits.values()) == z["first_residual"]
    assert sum(limits[k]["n"] for k in ("chord", "edge", "joint")) == z["lp_outside"]
    v = limits["inside"]
    assert v["n"] == v["margin_tried"] == z["lp_inside"] == v["hard_within_eps"]
    assert 0 <= v["margin_verified"] <= v["margin_tried"] - v["margin_failed"]
