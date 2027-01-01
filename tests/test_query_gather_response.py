from experiments.structure.query_gather_response import tables, totals


def test_missing_seeds_and_false_peers_are_visible():
    arms = {"single": set(), "tied": {2}, "all": {2, 3}}
    cases = [
        (4, 1, arms, [("physical", {1, 2, 4}), ("physical", {2, 3}), ("physical", {1})])
    ]
    z = totals(cases, "physical", "all", False)
    assert z["active"] == 2 and z["responding"] == 3 and z["exact"] == 0
    assert z["recovered"] == 1 and z["extra"] == 3 and z["omitted"] == 1
    assert z["active_designs"] == z["spurious_designs"] == 1
    m = totals(cases, "physical", "all", True)
    assert m["active"] == 1 and m["edits"] == 2 and m["extra"] == 1


def test_one_design_cannot_satisfy_the_ten_design_gate_by_repetition():
    a = (
        2,
        1,
        {"single": set(), "all": {2, 3}, "tied": {2}},
        [("physical", {1, 2})] * 14,
    )
    assert not any(r["edit_gate"] for r in tables([a]))
    assert {r["method"] for r in tables([a] * 10) if r["edit_gate"]} == {"tied"}
