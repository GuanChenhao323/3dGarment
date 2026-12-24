from paper.plot_closure_transfer import read


def test_opportunity_breakdown():
    totals = read("gather_opportunity")
    cross = read("gather_opportunity_cross")
    for group in ("all", "unseen", "novel", "peak", "rest"):
        d = {r["stage"]: int(r["designs"]) for r in totals if r["group"] == group}
        z = [r for r in cross if r["group"] == group]
        assert len(z) == 8
        assert d["all"] == d["required"] + d["no_gather"]
        assert d["required"] == d["incomplete"] + d["complete"]
        assert d["complete"] == d["unsigned"] + d["signed"]
        assert d["signed"] == d["equal_pass"] + d["opportunity"]
        assert (
            d["opportunity"]
            == d["captured"] + d["miss"]
            == sum(int(r["designs"]) for r in z)
        )
        for stage, col in (
            ("gather_ref", "gather_ref"),
            ("captured", "late"),
            ("declared", "declared"),
        ):
            assert d[stage] == sum(int(r["designs"]) * int(r[col]) for r in z)
        assert d["gather_ref"] - d["captured"] == d["rescued"] - d["ref_loss"]
        assert d["declared"] - d["gather_ref"] == d["ease_gain"] - d["ease_loss"]
        assert d["rescued"] == sum(v for k, v in d.items() if k.startswith("miss_"))
        assert d["opportunity"] - d["gather_ref"] == sum(
            v for k, v in d.items() if k.startswith("fail_")
        )
        assert (
            d["gain_only_gather_error"]
            <= d["gain_gather_error"]
            <= d["captured"]
            <= d["gain"]
        )
        if group == "all":
            assert (d["all"], d["gain"], d["loss"]) == (500, 22, 1)
    groups = {r["stage"]: int(r["structures"]) for r in totals if r["group"] == "all"}
    assert groups["all"] == 325
    (gate,) = read("gather_opportunity_gate")
    assert int(gate["upstream"]) == int(2 * groups["signed"] < groups["required"])
    assert int(gate["prediction"]) == int(2 * groups["rescued"] > groups["miss"])
