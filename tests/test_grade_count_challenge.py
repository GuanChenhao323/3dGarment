from collections import Counter

from experiments.structure.grade_count_challenge import classify, label


def test_focal_vs_collateral_errors():
    ab, ac, cc, bd, ae = ("a", "b"), ("a", "c"), ("c", "c"), ("b", "d"), ("a", "e")
    truth = Counter({ab: 1, cc: 2, ae: 1})
    old = Counter({cc: 2, bd: 1})
    new = Counter({ab: 1, cc: 1, ac: 2})
    assert label(ab, set("abce"), truth, old, 1) == "fix"
    assert label(cc, set("abce"), truth, old, 1) == "break"
    assert label(bd, set("abce"), truth, old, 0) == "extra"
    assert label(ab, set("abce"), truth, old, 2) == "swap"
    z = classify(truth, set("abce"), set("abcd"), old, new, ab)
    assert z["retained_fixed"] == 1 and z["retained_other_fixed"] == 0
    assert z["retained_broken"] == z["retained_other_broken"] == 2
    assert z["extra_other_fixed"] == 1 and z["missing"] == 1
    assert z["wrong"] == 3
