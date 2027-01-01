import numpy as np

from experiments.structure.incident_shortlist import prefix, top


def test_deduplicate_rank_and_keep_intact():
    source = (
        np.array([1, 2, 3]),
        {1: [(1.2, 1.5)], 2: [(1.2, 1.5), (1.5, 1.2)], 3: [(1.5, 1.5)]},
    )
    a = top(source, np.array([0.0, 0.9, 0.9, 0.3]))
    assert a.tolist() == [[1.2, 1.5], [1.5, 1.2], [1.5, 1.5]]
    truth = [("gather", True, 1.5, 100.0)] * 2
    assert prefix(a[:2], truth) == [False] * 3
    assert prefix(a, truth) == [False, True, True]
