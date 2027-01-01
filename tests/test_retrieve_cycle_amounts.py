import numpy as np

from experiments.structure.retrieve_cycle_amounts import choose, materialize


def test_vector_votes_are_intact_and_resolve_ties_by_similarity():
    x = np.array([[0, 1.6, 0.02], [0, 1.5, 0.05], [0, 1.49, 0.058], [0, 1.48, 0.10]])
    idx, j = choose(x, np.arange(4), np.array([1.0, 0.6, 0.8, 0.2]), [0, 3, 2])
    assert idx.tolist() == [0, 2, 1, 3] and j == 1
    ops = [0, ["gather", 0, 1.6], ["ease", 1, 0.02]]
    materialize(ops, [0, 1, 2], x[idx[j]])
    assert ops == [0, ["gather", 0, 1.49], ["ease", 1, 0.058]]


def test_all_equal_still_has_a_stable_rank():
    ranks = np.arange(36)[::-1]
    ids, j = choose(np.zeros((36, 1)), ranks, np.ones(36), [0])
    assert ranks[ids].tolist() == list(range(32)) and j == 0
