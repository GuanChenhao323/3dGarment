import pytest

from experiments.structure.draw_graph_vote import shared, vote


def test_vote_by_graph_not_single_slot():
    assert vote([[1, 2], [2, 1], [1, 1]] * 3) == 0
    assert vote([[0, 0]] + [[2, 1], [1, 1]] * 4) == 1
    assert vote([[0, i] for i in range(7)] + [[0, 6], [0, 6]]) == 6
    with pytest.raises(ValueError):
        vote([[0, 0]] * 8)


def test_reuse_only_exact_streams():
    assert shared({"joint": [1, 2], "first": [2, 1], "vote": [2, 1]}) == {
        "joint": "joint",
        "first": "first",
        "vote": "first",
    }
    assert shared({"joint": [1, 2], "first": [2, 1], "vote": [1, 2]})["vote"] == "joint"
