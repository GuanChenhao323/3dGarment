from grade_partner_flags import decision, diagnostics


def test_cancelled_vote_and_half_threshold():
    x = diagnostics(
        [16, 16, 4], {"n": 2, "counts": [1, 1, 1]}, {"n": 4, "counts": [0, 4, 2]}
    )
    assert x["ease"]["original"] == x["common"]["target"] == x["flags"]["tie"] == 1
    assert x["ease"]["separated"] == 1 and x["large"]["separated"] == 0


def test_improvement_must_beat_shift():
    d = {
        ("both", "flags"): 10,
        ("novel", "joint"): 12,
        ("novel", "flags"): 12,
        ("all", "joint"): 340,
        ("all", "frequency"): 330,
        ("all", "flags"): 341,
        ("all", "shift"): 341,
    }
    assert not decision(d)["advance"]
    d["all", "shift"] = 339
    assert decision(d)["advance"]
