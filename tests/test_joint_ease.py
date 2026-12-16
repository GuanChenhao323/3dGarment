from attach_joint_ease import ARMS, complete

from tests.test_plan_evidence_tables import SIZES, read


def test_only_equalities_can_be_relaxed():
    ease = ["ease", 0, 0.02]
    gather = ["gather", 1, 1.4]
    pred = {k: ([ease, gather, ease], None) for k in ARMS[3:]}
    v = complete([gather, 0, 0], [ease, ease, 0], pred)
    assert v["lookup"] == [gather, ease, 0]
    assert v["fixed"] == [gather, ["ease", 0, 0.05], 0]
    assert all(v[k] == [gather, 0, ease] for k in pred)


def test_protected_gathers_and_fixed_outcomes():
    base = {
        r["support"]: r for r in read("bounded_centers_scores") if r["method"] == "free"
    }
    scores = {(r["support"], r["method"]): r for r in read("joint_ease_scores")}
    assert len(scores) == len(SIZES) * len(ARMS)
    for (tag, k), s in scores.items():
        b = base[tag]
        assert s["n"] == SIZES[tag]
        for f in ("valid", "verified", "complete", "matched", "gather_hits"):
            assert s[f] == b[f]
        assert (
            s["correct"]
            == s["plain_hits"] + s["ease_hits"] + s["gather_hits"]
            <= s["matched"]
        )
        assert (
            s["ease_hits"]
            <= s["ease_side"]
            <= s["ease_kind"]
            <= min(s["matched_ease"], s["ease_pred"])
        )
        assert s["joint"] <= min(s["full_rule"], s["verified"], s["self_pass"])
        assert (
            s["verified"]
            == s["joint"] + s["ease_only"] + s["other_error"] + s["self_only"]
        )
        if k == "separate":
            for f in ("joint", "full_side", "full_rule", "self_pass", "exact_joint"):
                assert s[f] == b[f]
    pairs = read("joint_ease_pairs")
    assert len(pairs) == 80
    for r in pairs:
        n = SIZES[r["support"]]
        d = r["higher"] - r["lower"]
        a, b = [scores[r["support"], r[k]][r["metric"]] for k in ("method", "control")]
        assert r["n"] == r["higher"] + r["lower"] + r["tied"] == n
        assert d == a - b and r["ppm"] == round(1e6 * d / n)
