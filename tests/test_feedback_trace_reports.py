"""Verify the paired substitution and cut audit denominators against S278."""

from tests.test_plan_evidence_tables import read


def test_cuts():
    scores = {
        (z["arm"], z["model"]): z
        for z in read("panel_feedback_scores")
        if z["stage"] == "final"
    }
    cuts = read("feedback_cut_trace")
    assert len([z for z in cuts if z["check"] == "all"]) == 9
    for z in cuts:
        assert z["n"] == 42
        assert 0 <= z["same_defect"] <= min(z["defects"], z["baseline_defects"])
        assert z["same_panel"] <= min(z["panels"], z["baseline_panels"])
        assert z["same_design"] <= min(z["designs"], z["baseline_designs"])
        if z["check"] == "all":
            assert z["designs"] == scores[z["arm"], z["model"]]["t1_fail"]
            assert z["baseline_designs"] == (
                14 if z["base"] == "target" else scores[z["arm"], "coupled"]["t1_fail"]
            )


def test_map_changes():
    data = read("feedback_map_trace")
    assert len(data) == 8
    for event in ("gain", "loss"):
        rows = {
            (z["new_panels"], z["new_edges"]): z for z in data if z["event"] == event
        }
        assert len(rows) == 4 and all(z["comparisons"] == 2 for z in rows.values())
        assert len({z["changed_panels"] for z in rows.values()}) == 1
        if event == "loss":
            assert rows[0, 0]["complete"] == 2 and rows[1, 1]["complete"] == 0
        else:
            assert rows[1, 1]["complete"] == 2
