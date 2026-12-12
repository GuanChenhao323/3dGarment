import pytest

pytest.importorskip("torch")
from score_cut_panels import check


def test_predicted_passes_are_independent_of_reference():
    base = {"over": 1, "verified": 0, "t1_fail": 1}
    v = {
        "verified": 0,
        "over": 2,
        "repaired": 0,
        "harmed": 1,
        "switch": 1,
        "vertex_outside": 0,
        "pred_loss": 0,
        "t1_fail": 0,
    }
    check(v, base, "bounded")
    with pytest.raises(ValueError):
        check({**v, "pred_loss": 1}, base, "closure")
    with pytest.raises(ValueError):
        check({**v, "vertex_outside": 1}, base, "bounded")
    with pytest.raises(ValueError):
        check(v, {**base, "verified": 1}, "whole")
