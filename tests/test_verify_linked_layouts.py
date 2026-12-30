import numpy as np
import pytest

from experiments.structure.verify_linked_layouts import check_scores, dominance


def test_clockwise_permutation_in_each_slot():
    a = np.arange(12).reshape(3, 4)
    draws = {
        "ranked": a * 0,
        "linked": a,
        "permuted": np.column_stack([a[[1, 2, 0], :2], a[[2, 0, 1], 2:]]),
    }
    offsets = np.array([0, 2, 4])
    check_scores(offsets, draws)
    draws["permuted"][:, 1] = a[:, 1]
    with pytest.raises(ValueError, match="Broken score"):
        check_scores(offsets, draws)


def test_compare_only_against_unexcluded_graphs():
    cost = np.array([0.0, 1.0, 2.0, 3.0])
    pool = [("a", np.array([0, 2])), ("b", np.array([1, 3]))]
    dominance(cost, pool[1][1], {"a"}, pool)
    with pytest.raises(ValueError, match="Cheaper"):
        dominance(cost, pool[1][1], set(), pool)
