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
