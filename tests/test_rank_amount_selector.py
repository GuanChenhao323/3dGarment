import pytest
from rank_amount_selector import depth, tables


def test_ties_favor_median_then_lower():
    s = {"scores": [5, 5, 5], "choice": 1}
    assert depth(s, [1, 2, 3], [1, 0, 0], 1) == 2
    assert depth(s, [1, 2, 3], [0, 0, 1], 1) == 3
    with pytest.raises(ValueError):
        depth(s, [1, 2, 3], [0, 0, 0], 1)


def test_unavailable_in_denominator():
    r = {
        "available": 1,
        "missed": 1,
        "blocked": 0,
        "whole": 0,
        "mixed": 1,
        "depths": {"image": 3},
    }
    rows = [r, {**r, "available": 0, "missed": 0, "mixed": 0, "depths": {}}]
    (a,) = [
        v
        for v in tables(rows)["number_ranks.csv"]
        if v["support"] == "all" and v["method"] == "image"
    ]
    assert (a["n"], a["top2"], a["top3"], a["top15"]) == (2, 0, 1, 1)
