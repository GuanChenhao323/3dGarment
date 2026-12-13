from canonical_lookup_counts import differences


def test_ignore_only_symmetric_order():
    a, b = ["a", 1], ["b", 2]
    eq = ["seam_equal", a, b]
    ab = ["gather", a, b, 1.1]
    flipped = ["gather", b, a, 1.1]
    assert differences([eq], [["seam_equal", b, a]], True, 1)["same_separate"] == 1
    assert differences([ab], [flipped], True, 1)["disagree"] == 1
    assert differences([ab], [flipped], True, 1)["amount_only"] == 0
    assert differences([ab], [["gather", a, b, 1.4]], True, 1)["amount_only"] == 1
    assert not differences([], [], False, 0)["same_separate"]
