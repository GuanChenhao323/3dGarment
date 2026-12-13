import pytest
from grade_gather_peers import association, auc


def test_true_direction_only():
    ops = [["gather", ["a", i], ["b", i], r] for i, r in enumerate((1.3, 1.7, 1.4))]
    truth = [[*t[:3], 1.4] for t in ops]
    truth[-1][1:3] = truth[-1][1:3][::-1]
    graph = {
        "slots": [0, 1, 2],
        "pairs": [[0, 1], [0, 2], [1, 2]],
        "shuffle": [2, 1, 0],
        "scores": [0.9, 0.4, 0.1],
    }
    links = association(graph, ops, truth)
    assert len(links) == 1 and links[0][:3] == [1, 0.9, 0.1]
    with pytest.raises(ValueError):
        association({**graph, "pairs": []}, ops, truth)
    assert auc([1, 0, 1], [1, 0, 0]) == 750000
    assert auc([0], [1]) == -1
