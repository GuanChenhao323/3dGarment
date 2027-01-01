from experiments.structure import proposal_discordance as s


def test_loss_order():
    x = {"complete": 0, "t2": 0, "t1_fail": 1, "over": 1, "verified": 0}
    for k, g in (
        ("complete", "incomplete"),
        ("t2", "t2"),
        ("t1_fail", "cut"),
        ("over", "residual"),
        ("verified", "rematch"),
    ):
        assert s.reason(x) == g
        x[k] = 1 - x[k]
    assert s.reason(x) == "pass"


def test_selected_auto_can_pass_geometry_without_program():
    t = {"verified": 1, "full_rule": 0, "joint": 0, "own": 1, "complete": 1, "t2": 1}
    plan = {
        "pairs": {"learned": {"lookup": {"pick": {"spatial": 1}, "values": [None, t]}}}
    }
    grade = {
        "results": {
            "program_procedure": {
                **t,
                "over": 0,
                "matched": 8,
                "correct": 6,
                "t1_fail": 0,
            }
        }
    }
    y = s.outcome(plan, None, grade, "lookup")
    assert y["errors"] == 2 and s.profile(y) == "v1_f0_s1"
