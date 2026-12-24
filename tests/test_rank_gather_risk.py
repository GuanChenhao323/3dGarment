import pytest

from experiments.structure.rank_gather_risk import gap, rankings


def test_symmetric():
    x = ["gather", 0, 1.5]
    assert gap([120, 120], x) > 0 and gap([180, 120], x) < 0
    assert gap([180, 120], x) == pytest.approx(gap([120, 180], ["gather", 1, 1.5]))


def test_budget():
    rows = [
        {"rank": i, "signals": [{"pos": 0, "weak": -i, "interval": i, "geometry": i}]}
        for i in range(1, 21)
    ]
    t = rankings(rows)
    assert t["weak_10"] == {(1, 0), (2, 0)}
    assert t["joint_10"] == {(19, 0), (20, 0)}
    assert t["interval_5"] < t["interval_10"] < t["interval_20"]
