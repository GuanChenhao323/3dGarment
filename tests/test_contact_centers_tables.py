from tests.test_degree_forest_tables import records


def test_all_original_and_joint_witnesses():
    score = {
        (r["group"], r["source"], r["arm"]): r
        for name in ("contact_numbers_plans", "contact_numbers_drawings")
        for r in records(name)
    }
    t = records("contact_centers_scores")
    assert len(t) == 12
    for r in t:
        s = r["source"]
        plan = s in ("both", "pair")
        base = score[r["group"], s, "original"]
        assert r["direction"] == base["side" if plan else "full_side"]
        for arm in ("original", "joint"):
            assert (
                r[arm] == score[r["group"], s, arm]["signed" if plan else "full_rule"]
            )
        assert (
            r["outside"] <= r["loss"]
            and r["joint"] - r["original"] == r["gain"] - r["loss"]
        )
        for k in ("gain", "loss"):
            assert r[k] == sum(
                r[k + "_" + u] for u in ("ease", "gather", "either", "combined")
            )
        assert (
            max(r["joint"], r["original"])
            <= r["switch"]
            <= r["union"]
            <= r["direction"]
        )
        assert r["joint"] <= r["menu"] == r["scalar"] <= r["union"]
        if r["group"] == "all":
            assert r["menu"] - r["original"] < 5
    a = {r["source"]: r for r in t if r["group"] == "all"}
    assert [a["both"][k] for k in ("loss_ease", "loss_gather", "outside")] == [11, 4, 8]
    assert [a[s]["menu"] for s in ("both", "pair", "geometry", "program")] == [
        123,
        119,
        73,
        71,
    ]
