import pytest
from compare_contour_covariance import breakdown
from grade_panel_identity import auc, choice_flow


def test_auc_counts_ties_and_strata():
    a = auc([1, 1, 0, 0], [3, 2, 2, 1], [3, 4, 4, 5])
    assert a["auc_ppm"] == 875000 and a["within_ppm"] == 500000
    assert a["twice_wins"] == 7 and a["within_twice"] == 1
    assert auc([1, 0], [1, 2], [1, 2])["within_ppm"] == -1
    with pytest.raises(ValueError):
        auc([1, 1], [1, 2], [1, 2])


def test_fallback_preserves_old_violations():
    a = {"valid": 1, "matched": 3, "unmatched": 2, "over": 1, "complete": 0}
    r = {"choice": {"relative": 1}, "scores": {"no_ease": a}, "pairs": 5}
    t = breakdown([choice_flow(r, "relative")], "base")
    assert t["stable"] == 3 and t["absent"] == 2 and t["still_bad"] == 1
    assert t["corrected"] == t["introduced"] == 0
