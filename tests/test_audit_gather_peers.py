import pytest
from audit_gather_peers import best, measure


def test_hull_and_unmatched():
    v = measure(
        [1, 2, 5], {"before": [0.60, 0.65, 0.76]}, {1: 0.7, 2: 0.7}, {1: 100, 2: 50}
    )
    a = v[0]["scores"]
    assert a["before_mean"] == pytest.approx(-7.5)
    assert a["before_equal_hull"] == pytest.approx(-5)
    assert a["before_all_hull"] == 0 and v[0]["degree"] == 2
    assert v[1]["scores"]["before_equal_hull"] == pytest.approx(-2.5)
    with pytest.raises(ValueError):
        best([], 0.8)
