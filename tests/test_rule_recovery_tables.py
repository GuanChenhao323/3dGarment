from tests.test_completed_tables import rows


def test_rule_recovery_tables():
    values = rows("rule_recovery")
    index = {(x["support"], x["map"], x["method"], x["subset"]): x for x in values}
    assert len(values) == len(index) == 160
    for (s, p, m, k), x in index.items():
        assert x["n"] == (500 if s == "total" else 111)
        assert (
            x["exact"]
            <= x["one"]
            <= x["longer"]
            <= x["three"]
            <= x["side"]
            <= x["kind"]
            <= x["match"]
            <= x["target"]
        )
        if p == "pinned":
            assert x["match"] == index[s, p, "equal", k]["match"]
        if k != "all":
            continue
        for f in (
            "target",
            "pred",
            "match",
            "kind",
            "side",
            "exact",
            "one",
            "three",
            "longer",
        ):
            assert x[f] == sum(
                index[s, p, m, j][f] for j in ("seam_equal", "ease", "gather")
            )
        assert (
            x["full_exact"]
            <= x["full_rule"]
            <= x["full_side"]
            <= x["complete"]
            <= x["n"]
        )
        if p == "own":
            assert (
                x["exact_verified_rule"]
                <= x["verified_rule"]
                <= x["verified"]
                <= x["t2"]
                <= x["n"]
            )
            assert x["verified_rule"] <= x["t2_rule"] <= x["full_rule"]
    for r in rows("rule_recovery_pairs"):
        a, b = [
            index[r["support"], r["map"], m, r["subset"]]
            for m in (r["left"], r["right"])
        ]
        assert a[r["metric"]] - b[r["metric"]] == r["delta"]
        assert r["gain"] + r["loss"] <= r["n"]
        assert round(r["delta"] * 1e6 / r["n"]) == r["mean_ppm"]


def test_verified_breakdown():
    model = {
        x["method"]: x
        for x in rows("rule_recovery")
        if x["map"] == "own" and x["subset"] == "all" and x["support"] == "total"
    }
    for x in rows("verified_rule_errors"):
        v = model[x["method"]]
        assert (
            v["verified"]
            == x["verified"]
            == x["all_correct"] + x["ease_only"] + x["others"]
        )
        assert x["all_correct"] == v["verified_rule"]
        for k in ("seam_equal", "ease", "gather"):
            assert 0 <= x[k + "_bad"] <= x[k + "_n"]
        assert x["ease_only"] <= x["ease_bad"]


def test_calibrated_recovery():
    for table, n, target in [
        ("target_instructions", 500, 14266),
        ("pilot_instructions", 8, 242),
    ]:
        for x in rows(table):
            assert x["n"] == n
            assert (
                x["exact"]
                <= x["one"]
                <= x["longer"]
                <= x["three"]
                <= x["side"]
                <= x["kind"]
                <= x["match"]
                <= x["target"]
            )
            if x["subset"] == "all":
                assert x["target"] == target
                assert (
                    x["full_exact"]
                    <= x["full_rule"]
                    <= x["full_side"]
                    <= x["complete"]
                    <= n
                )
                if x["source"] == "target" and x["method"] == "embedded":
                    assert x["full_exact"] == n and x["exact"] == target
