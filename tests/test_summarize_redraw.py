from summarize_redraw import changes, decision, union


def test_same_candidate_only():
    r = {
        "prior": {
            "geometry": {"verified": 1, "incidence": 0},
            "program": {"verified": 0, "incidence": 1},
        }
    }
    assert not union(r, "incidence_verified", "prior")


def test_overlapping_candidates_count_once():
    r = {
        "scores": {
            "geometry": {"joint": 1},
            "program": {"joint": 1},
            "joint": {"joint": 0},
        },
        "prior": {"geometry": {"joint": 0}, "program": {"joint": 1}},
    }
    a = changes([r], "joint")
    assert a["either_redraw"] == a["control_gain"] == 1
    assert a["original_gain"] == a["original_loss"] == 0


def test_both_gates_required():
    rows = [
        {"support": "all", "metric": "verified", "control_gain": 10},
        {"support": "opportunity", "metric": "incidence_verified", "either_redraw": 5},
    ]
    assert decision(rows)["consider_selection"]
    rows[0]["control_gain"] = 9
    assert not decision(rows)["consider_selection"]
    rows[0]["control_gain"] = 12
    rows[1]["either_redraw"] = 4
    assert not decision(rows)["consider_selection"]
