import pytest

from experiments.structure.rank_repeated_presence import find, rank


def test_rank_uses_only_omitted_panel_groups():
    keys = [("a",), ("b",), ("a", "b"), ("c",), ("d",), ("e",)]
    groups = [[0, 1, 2], [3, 4], [5]]
    odds = [-2, -2, 8, -1, -1, 10]
    pick = [0] * 6
    assert rank(groups, keys, pick, odds, False) == [0, 1]
    assert rank(groups, keys, pick, odds, True) == [1, 0]
    assert find([1, 0], [[0, 2, 0]]) == [2]
    pick[0] = 1
    assert rank(groups, keys, pick, odds, False) == [1]
    with pytest.raises(ValueError):
        find([1], [[0, 2, 0]])
