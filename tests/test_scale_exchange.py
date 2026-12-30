from collections import Counter
from itertools import permutations, product

import numpy as np
import pytest

from experiments.structure.scale_exchange import distribution, minimum


def test_histogram():
    blocks = [[[1, 0, 1], [1, 0, 0], [0, 1, 1]], [[0, 0], [1, 0]], [[1]]]

    def sums(a):
        return [
            sum(a[i][j] for i, j in enumerate(p)) for p in permutations(range(len(a)))
        ]

    assert distribution(blocks) == Counter(map(sum, product(*map(sums, blocks))))
    with pytest.raises(ValueError):
        distribution([[[1, 0]]])


def test_cannot_mix_roots_or_reuse_components():
    a = [[(0, 1), (1, 2)], [(0, 2), (1, 1)]]
    b = [[(2, 1)]]
    assert minimum([[a, []], [b, []]], [1, 1, 1]) == -1
    assert minimum([[a, []], [b, b]], [1, 1, 1]) == 1
    assert minimum([[a, []], [b, b]], [3, 1, 1]) == 0
    assert minimum([[[()]]], []) == 0


def test_cost_is_best_joint_match():
    rng = np.random.default_rng(364)
    for _ in range(30):
        options = [
            [
                [
                    [
                        (2 * i, int(rng.integers(1, 8))),
                        (2 * i + 1, int(rng.integers(1, 8))),
                    ]
                    for _ in range(int(rng.integers(0, 4)))
                ]
                for j in range(3)
            ]
            for i in range(3)
        ]
        allowed = list(map(int, rng.integers(1, 8, size=6)))
        costs = []
        for order in permutations(range(3)):
            for roots in product(*(options[i][j] for i, j in enumerate(order))):
                costs.append(
                    sum(not (mask & allowed[k]) for row in roots for k, mask in row)
                )
        assert minimum(options, allowed) == min(costs, default=-1)
