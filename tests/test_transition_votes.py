import numpy as np

from experiments.structure.transition_votes import choose, index_training, votes


def test_endpoint_grouping_and_order():
    keys = [("a",), ("b",), ("a", "a"), ("b", "b")]
    y = np.array([[1, 1, 0, 0], [1, 1, 0, 0], [1, 1, 1, 1], [1, 0, 0, 0]])
    centers, bank = index_training(
        keys, y, np.array([[1.0, 0.0], [0.0, 1.0], [2.0, 0.0], [1.0, 1.0]])
    )
    assert len(centers) == 3
    assert np.allclose(centers[1], np.sqrt(0.5))
    assert len(bank["whole"]) == 2 and len(bank["connected"]) == 4
    assert votes([(2, 1), (1, 0), (0, 1)], np.array([0.0, 1.0, 0.0])) == [
        [0, 1, 1.0],
        [1, 0, -1.0],
        [2, 1, 1.0],
    ]


def test_abstain_on_short_support_and_disagreement():
    v = [[1, 2, 0.5], [2, 3, 0.1], [4, 5, 0.2]]
    r = {"valid": 1, "id": 3, "query": v[:2], "shift": v}
    assert choose([r], "one") == 3
    assert choose([r], "three") == -1
    assert choose([r], "shift") == 3
    r["query"] = v[:2] + [[1, 4, -0.1]]
    assert choose([r], "three") == -1
    r["valid"] = 0
    assert choose([r], "one") == -1
