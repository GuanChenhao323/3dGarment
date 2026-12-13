import pytest
from score_rule_recovery import agreement, score

A = ("left", 0)
B = ("right", 1)
X = ("x", 2)
Y = ("y", 1)


def run(op):
    truth = {(X, Y): ("gather", X, 1.5, 200)}
    return score(
        truth,
        [[A, B, 1]],
        [op],
        [{"source": "gt_match", "type": "gather", "gt": [Y, X], "stitch": 0}],
    )


def test_direction_and_ratio():
    good = run(["gather", B, A, 1.5])
    assert good["all"]["full_rule"] == good["other_gather"]["exact"] == 1
    wrong = run(["gather", A, B, 1.5])
    assert wrong["all"]["complete"] == wrong["gather"]["kind"] == 1
    assert wrong["gather"]["side"] == wrong["all"]["full_rule"] == 0
    amount = run(["gather", B, A, 1.52])
    assert amount["gather"]["three"] == 1
    assert amount["gather"]["longer"] == amount["gather"]["one"] == 0
    plain = run(["seam_equal", A, B])
    assert plain["all"]["complete"] == 1 and not plain["all"]["full_side"]
    assert plain["gather"]["match"] == 1 and plain["gather"]["pred"] == 0


def test_ease_is_a_cap():
    r = agreement("ease", 0.05, 200, ["ease", B, A, 0.065], B)
    assert r["three"] and not r["longer"]
    assert not agreement("ease", 0.05, 200, ["seam_equal", A, B], B)


def test_rejections_and_address_failures():
    t = {(X, Y): ("gather", X, 1.5, 200)}
    r = score(t, [], [], [])["all"]
    assert r["target"] == 1 and not r["match"] and not r["full_rule"]
    with pytest.raises(ValueError):
        score(t, [[A, B, 1]], [], [{"source": "declared", "stitch": 0}])
    with pytest.raises(ValueError):
        score(
            t,
            [[A, B, 1]],
            [["gather", X, Y, 1.5]],
            [{"source": "unmatched", "stitch": 0}],
        )
