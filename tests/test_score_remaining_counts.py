import pytest

pytest.importorskip("torch")
from score_remaining_counts import hits, measure


def test_plan_totals_are_joint_and_separate_from_generation():
    assert hits([3, 9], [3, 10]) == {"plan_panels": 1, "plan_seams": 0, "plan_both": 0}
    assert hits([2, 9], [2, 9])["plan_both"] == 1
    assert hits([-1, -1], [0, 1])["plan_both"] == 0
    with pytest.raises(ValueError):
        hits([1], [1, 2])


@pytest.mark.parametrize("status", ["limit", "generation_rejected"])
def test_failed_drawings_remain_in_denominator(status):
    row = measure({"status": status}, None, None, None, None, {})
    assert row[status] == 1
    assert sum(row.values()) == 1
