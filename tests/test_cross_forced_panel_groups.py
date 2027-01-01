from experiments.structure.cross_forced_panel_groups import scope


def test_complete_group_does_not_imply_successful_insertion():
    h = {"ref_split": 0, "blocks": 1, "co_absent": 2, "missing_panels": 2, "extras": 0}
    events = [[5, 2, 0]]
    assert scope(h, events, [5]) == ("insert", [1])
    assert scope(h, events, [1, 3, 4, 5]) == ("outside", [4])
    assert scope({**h, "extras": 1}, events, [5])[0] == "replace"
    assert scope({**h, "missing_panels": 3}, events, [5])[0] == "more_missing"
    assert scope(
        {**h, "blocks": 2, "co_absent": 4, "missing_panels": 4},
        events + [[6, 2, 0]],
        [6, 5],
    ) == ("more_missing", [2, 1])
