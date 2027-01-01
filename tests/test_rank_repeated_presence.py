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


def test_table_counts_designs_separately_from_groups():
    from experiments.structure.rank_repeated_presence import table

    z = {
        "novel": True,
        "unseen": True,
        "missing": False,
        "scores": {"height": {"incidence": 0}},
    }
    methods = ("panels", "all_slots", "shift_all_slots", "shift_panels")
    rows = table([(z, {key: [1, 3] for key in methods}, [2, 0, 1])])
    assert len(rows) == 16
    for r in rows:
        if r["group"] == "missing":
            assert r["cases"] == r["events"] == 0
        else:
            assert r["cases"] == r["graph_miss_top1"] == r["all_in_three"] == 1
            assert r["events"] == r["top3"] == 2 and r["candidates"] == 3
