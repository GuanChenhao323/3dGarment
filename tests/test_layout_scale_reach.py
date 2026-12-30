import pytest

from experiments.structure.layout_scale_reach import cause


def test_single_change_is_sufficient_only_at_level_six():
    assert cause(0, 0) == "order"
    assert cause(1, 2) == "roles"
    assert cause(3, 5) == "range"
    assert cause(5, 7) == "switch"
    assert cause(6, 7) == "amount"
    assert cause(7, 7) == "pass"
    for a, b in [(0, 5), (4, 2), (7, 8)]:
        with pytest.raises(ValueError):
            cause(a, b)
