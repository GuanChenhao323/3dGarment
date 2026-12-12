import pytest
from diagnose_shared_lengths import PRED, explain, mismatch, summarize

A = ["a", 0]
B = ["b", 0]


def test_partition():
    truth = ["gather", A, B, 1.5]
    assert explain(truth, ["gather", A, B, 1.48], 144.0, 100.0) == "margin"
    assert explain(truth, ["gather", A, B, 1.4], 140.0, 100.0) == "amount"
    assert explain(truth, ["seam_equal", A, B], 100.0, 100.0) == "wrong_kind"
    assert explain(truth, ["gather", B, A, 1.5], 100.0, 150.0) == "wrong_side"
    assert explain(truth, truth, 120.0, 100.0) == "unresolved"
    assert explain(["ease", A, B, 0.05], ["ease", A, B, 0.07], 109.0, 100.0) == "margin"
    assert mismatch(["seam_equal", A, B], ["seam_equal", B, A]) == "same_rule"
    with pytest.raises(ValueError):
        explain(truth, truth, 150.0, 100.0)
    with pytest.raises(ValueError):
        mismatch(truth, ["seam_equal", B, ["z", 1]])


def test_invalid_retained():
    r = {"rank": 1, "unseen": 0, **{m: {} for m in PRED}}
    for v in summarize([r]):
        assert v["n"] == int(v["subset"] == "all") and v["valid"] == 0
    r["equal"]["over"] = 1
    with pytest.raises(ValueError):
        summarize([r])
