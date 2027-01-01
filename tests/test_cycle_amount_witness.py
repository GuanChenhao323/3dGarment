from itertools import permutations

import numpy as np

from experiments.structure.cycle_amount_witness import common_match, hits, support


def test_common_source_across_components():
    assert not common_match([[1, 0], [0, 2]])
    assert common_match([[1, 6], [4, 2]])
    rng = np.random.default_rng(23)
    for n in range(1, 6):
        for _ in range(8):
            table = rng.integers(0, 8, (n, n)).tolist()
            assert common_match(table) == any(
                all(table[i][j] & (1 << k) for i, j in enumerate(perm))
                for k in range(3)
                for perm in permutations(range(n))
            )


def test_joint_numeric_vector_and_shared_source():
    truth = [("gather", True, 1.5, 150.0), ("ease", True, 0.08, 108.0)]
    points = np.array([[1.5, 0.02], [1.6, 0.08]])
    assert not hits(points, truth).any()
    groups = []
    for i in range(2):
        row = np.array([[truth[i][2]]])
        groups.append(
            ([i], [(truth[i][0], True, 0.0, None)], np.array([i]), row, row, row)
        )
    assert support({0: 0, 1: 1}, [(0, 0, 0, t) for t in truth], groups) == (
        2,
        0,
        [True, True, True],
    )
