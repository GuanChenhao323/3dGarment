import pytest
from grade_separate_dispute import compare, summarize
from separate_dispute import cross


def test_reuse_agreement_goals():
    a = [[1, 3], [2, 4]]
    b = [[3, 6], [2, 1]]
    assert cross(a, b, []) == a
    assert cross(a, b, [[0, 1, 0]]) == [b[0], a[1]]
    for v in ([[2, 0, 1]], [[0, 0, 1], [0, 1, 0]]):
        with pytest.raises(ValueError):
            cross(a, b, v)


def test_tradeoff_on_a_single_design():
    old = {"cut": 1, "over": [0, 1, 2], "exclusions": [0, 1], "rejected": 0}
    new = {"cut": 0, "over": [2], "exclusions": [2], "rejected": 0}
    rows = [{"scores": {"a": old, "b": new}, "complete": 1}]
    z = compare(rows, "b", "a")
    assert z["exclusions_repaired"] == 2 and z["exclusions_new"] == 1
    assert z["exclusions_better"] == z["cut_repaired"] == 1
    assert summarize(rows, "b")["clear"] == 0
    new["exclusions"] = []
    assert summarize(rows, "b")["clear"] == 1
    rows[0]["complete"] = 0
    assert summarize(rows, "b")["clear"] == 0
