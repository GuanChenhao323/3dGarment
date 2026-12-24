from paper.plot_closure_transfer import read


def test_closed_stages():
    totals = {(r["arm"], r["stage"]): r for r in read("motion_stages_scores")}
    assert len(totals) == 9
    transitions = read("motion_stages_transitions")
    assert len(transitions) == 12
    for arm in ("free", "independent", "shared"):
        t = [r for r in transitions if r["arm"] == arm]
        assert len(t) == 4 and sum(int(r["n"]) for r in t) == 500
        assert all(
            0 <= int(r["missing"]) <= int(r["n"])
            and int(r["projected"]) <= int(r["n"]) * int(r["linked"])
            for r in t
        )
        for stage in ("neutral", "linked", "projected"):
            s = totals[arm, stage]
            assert int(s["n"]) == 500 and int(s["over"]) <= int(s["seams"])
            assert 0 <= int(s["pass"]) <= 500 - int(s["missing"])
            if stage == "projected":
                assert int(s["pass"]) == sum(int(r["projected"]) for r in t)
            else:
                assert (
                    int(s["pass"])
                    <= int(s["witness"])
                    == sum(int(r["n"]) for r in t if int(r[stage]))
                )
                assert (
                    sum(
                        int(s[k])
                        for k in ("missing", "witness", "joint_block", "single_block")
                    )
                    == 500
                )
    pairs = read("motion_stages_pairs")
    assert len(pairs) == 9
    for r in pairs:
        a, b = [int(totals[r[k], r["stage"]][r["metric"]]) for k in ("a", "b")]
        assert a - b == int(r["gain"]) - int(r["loss"])
        assert int(r["lo"]) <= int(r["diff_ppm"]) == 2000 * (a - b) <= int(r["hi"])
