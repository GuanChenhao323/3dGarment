import itertools

import numpy as np
import pytest
import torch
from gather_cardinality import allocate, utility
from material_stages import lattice
from train_material_choice import N, decide


def test_counts_against_enumeration():
    rng = np.random.default_rng(1212)
    i = np.arange(4)
    for _ in range(8):
        scores = rng.integers(0, 4, (4, 5))
        cost = rng.integers(0, 4, (4, 5))
        for k in range(5):
            best = max(
                (scores[i, x].sum(), -cost[i, x].sum())
                for x in itertools.product(range(5), repeat=4)
                if np.count_nonzero(x) == k
            )
            pick = allocate(scores, cost, k)
            assert np.count_nonzero(pick) == k
            assert (scores[i, pick].sum(), -cost[i, pick].sum()) == best
    same = np.ones((3, 4))
    assert allocate(same, same, 1).tolist() == [1, 0, 0]
    with pytest.raises(ValueError):
        allocate(same, same, 4)


def test_vote_agrees_with_original():
    rng = np.random.default_rng(1)
    p = rng.random((11, 2 * N + 1))
    p /= p.sum(axis=1, keepdims=True)
    pre = rng.random((11, 2)) * 400
    u = utility(p, lattice(pre))
    best, _, v = decide(torch.tensor(p), torch.tensor(pre))
    assert np.allclose(u.max(1), v.numpy(), atol=1e-12, rtol=0)
    assert np.allclose(
        u[np.arange(len(p)), best.numpy()], v.numpy(), atol=1e-12, rtol=0
    )
