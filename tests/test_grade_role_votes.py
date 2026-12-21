from experiments.structure.grade_role_votes import METHODS, decision


def test_screen():
    rows = [
        {
            "method": k,
            "support": "all",
            "gather_type": 600,
            "full_rule": 90,
            "on_program": 78,
        }
        for k in METHODS
    ]
    data = {r["method"]: r for r in rows}
    data["separate"].update(gather_type=852, full_rule=95)
    assert decision(rows) == {"recovered": 252, "half": 1, "separate": 1, "locked": 0}
    data["separate_shift"]["full_rule"] = 95
    assert not decision(rows)["separate"]
    data["locked"].update(full_rule=96, on_program=77)
    assert not decision(rows)["locked"]


def test_vote_reports():
    from tests.test_plan_evidence_tables import read

    rows = read("role_votes")
    data = {(r["support"], r["method"]): r for r in rows}
    assert len(data) == len(rows) == 30 and [decision(rows)] == read("role_vote_gate")
    old = {(r["support"], r["method"]): r for r in read("visual_votes")}
    for (tag, m), r in data.items():
        if m in ("program", "pooled"):
            z = old[tag, m]
            assert all(r[k] == z[k] for k in r.keys() & z.keys())
            assert r["on_mode"] == z["attached"]
        if m.startswith("locked"):
            assert all(
                r[k] == data[tag, "program"][k]
                for k in (
                    "kind",
                    "direction",
                    "full_side",
                    "gather_type",
                    "gather_side",
                    "plain_hits",
                )
            )
        assert (
            r["hits"]
            == r["gather_hits"] + r["plain_hits"] + r["ease_hits"]
            <= r["matched"]
        )
        assert r["on_mode"] <= min(r["self_mode"], r["full_rule"])
        assert r["on_program"] <= min(r["self_program"], r["full_rule"])
        assert r["full_rule"] <= r["full_side"] <= r["n"]
    for r in read("role_vote_pairs"):
        t, k = r["support"], r["metric"]
        d = data[t, r["method"]]
        assert r["net"] == d[k] - data[t, r["control"]][k]
        if k in (
            "on_mode",
            "on_program",
            "full_rule",
            "full",
            "full_side",
            "kind",
            "direction",
        ):
            assert r["net"] == r["rise"] - r["fall"]
        assert r["lo_ppm"] <= r["hi_ppm"] and r["delta_ppm"] == round(
            r["net"] * 1e6 / d["n"]
        )


def test_best_list_is_weaker_than_per_seam_selection():
    from experiments.structure.role_vote_capacity import bounds

    data = {"program": [[1, 1], [1, 0], [1, 0]], "b": [[1, 1], [0, 1], [0, 0]]}
    z = bounds(data, ["program", "b"])
    assert z["whole_side"] == 1 and not z["whole_rule"]
    assert z["seam_rule"] == 1 and not z["seam_joint"] and z["gained"] == 1


def test_gain_always_uses_program_even_when_it_is_not_first():
    from experiments.structure.role_vote_capacity import bounds

    data = {"mode": [[1, 1], [0, 0], [0, 0]], "program": [[1, 1], [1, 0], [1, 0]]}
    assert bounds(data, ["mode", "program"])["gained"] == 0


def test_choice_bounds():
    from tests.test_plan_evidence_tables import read

    rows = read("role_vote_capacity")
    saved = next(
        r
        for r in read("visual_votes")
        if r["support"] == "all" and r["method"] == "program"
    )
    assert [r["pool"] for r in rows] == ["program", "plus", "locked", "all"]
    assert rows[0]["whole_joint"] == saved["joint"] == rows[0]["seam_joint"]
    assert rows[0]["whole_rule"] == saved["full_rule"]
    for j, r in enumerate(rows):
        assert (
            r["n"] == 500
            and r["complete"] == saved["complete"]
            and r["verified"] == saved["verified"]
        )
        assert r["gained"] == r["hits"] - rows[0]["hits"]
        for metric in ("side", "rule", "joint"):
            assert r["whole_" + metric] <= r["seam_" + metric]
        for k in ("whole_", "seam_"):
            assert r[k + "rule"] <= r[k + "side"]
            assert (
                r[k + "joint"]
                <= min(r["verified"], r[k + "rule"])
                <= r[k + "side"]
                <= r["complete"]
            )
            if j:
                for metric in ("side", "rule", "joint"):
                    assert r[k + metric] >= rows[j - 1][k + metric]
