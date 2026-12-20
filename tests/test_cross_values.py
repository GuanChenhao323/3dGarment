import pytest

from experiments.structure.cross_values import exchange, partition


def test_cross_keeps_donor_and_kind():
    a, b = ["gather", 0, 1.4], ["gather", 0, 1.5]
    e, f = ["ease", 1, 0.1], ["ease", 1, 0.03]
    c = ["gather", 1, 1.6]
    same, new = exchange([0, a, a, e, e], [a, c, b, f, c])
    assert not same
    assert new["forward"] == [0, a, b, f, e]
    assert new["reverse"] == [a, c, a, e, c]
    assert new["gather"] == [0, a, b, e, e]
    assert new["ease"] == [0, a, a, f, e]
    assert exchange([a, e, 0], [b, f, 0])[0]


def test_only_concordant_gains_can_transfer():
    row = {"hits": {"gap": 1, "named": 0, "forward": 1, "reverse": 0}, "agree": True}
    assert partition([row])[0]["agree"] == 1
    with pytest.raises(ValueError, match="attribution"):
        partition([{**row, "agree": False}])
