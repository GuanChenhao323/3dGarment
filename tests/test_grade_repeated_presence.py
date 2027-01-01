from experiments.structure.grade_repeated_presence import classify


def test_joint_omissions_do_not_count_missing_links():
    keys = [("a",), ("b",), ("c",), ("a", "b"), ("c", "c")]
    groups = [[0, 1, 3], [2, 4]]
    truth = set(keys)
    odds = [1.0, 1.0, 0.0, -2.5, 0.0]
    z, events = classify(groups, keys, truth, [0] * 5, odds)
    assert events == [[0, 2, 0]]
    assert z["missing_panels"] == 3 and z["co_absent"] == 2 and z["single"] == 1
    assert z["positive"] == 0 and z["panel_vote"] == 1
    z, _ = classify(groups, keys, truth, [1, 0, 0, 0, 0], odds)
    assert z["partial"] == 1 and z["split"] == 1 and not z["ref_split"]
    z, _ = classify(groups, keys, {("a",), ("new",)}, [0, 0, 1, 0, 0], odds)
    assert z["ref_split"] == 1 and z["single"] == 1 and not z["partial"]
    assert z["extras"] == z["absent_slots"] == 1
