from collections import Counter

import numpy as np
from scipy.optimize import check_grad

from experiments.structure.boundary_transitions import (
    N,
    conditionals,
    layout,
    matrix,
    menu,
    objective,
)


def test_cyclic_roles():
    keys = [("a",), ("b",), ("c",), ("a", "b"), ("a", "c")]
    vocab = [
        [(), (1, 1, 0)],
        [(), (1,)],
        [(), (1,)],
        [(), ((0, 0, 2),)],
        [(), ((1, 0, 0),)],
    ]
    bank = [[] for _ in range(10)]
    bank[7] = [([1], [0], 2), ([3], [0], 3)]
    bank[9] = [([5], [0], 4)]
    nodes, edges = layout(menu(keys, vocab, bank), [1, 3, 5, 7, 9])
    assert edges == [(7, 9, (2, 4), (5,), 0), (9, 7, (5,), (2, 4), 49)]
    hist = {key: Counter([i]) for key, i in conditionals(nodes, edges, {7: 1, 9: 0})}
    assert hist == {(7, ((19, 33), (86, 88))): Counter([1])}
    fg = objective(matrix(hist, bank))
    assert (
        check_grad(lambda x: fg(x)[0], lambda x: fg(x)[1], np.linspace(-0.1, 0.1, N))
        < 1e-5
    )


def test_cycle_requires_joint_update():
    from experiments.structure.evaluate_transitions import choose

    nodes = {
        0: np.array([0.0, -0.2]),
        1: np.array([0.0, -0.2]),
        2: np.array([0.0, -0.2]),
    }
    edges = [(a, b, (0, 1), (0, 1), 0) for a, b in ((0, 1), (1, 2), (2, 0))]
    w = np.zeros(98)
    w[8] = 1.0
    _, single, once, joint, width = choose(nodes, edges, w, nodes)
    assert single == once == dict.fromkeys(nodes, 0)
    assert joint == dict.fromkeys(nodes, 1) and width == 2


def test_fixed_neighbor_and_reversed_order():
    from experiments.structure.evaluate_transitions import choose

    z = {0: np.array([0.0, -0.2]), 1: np.array([1.0]), 2: np.array([0.0, -0.1])}
    edges = [(1, 0, (3,), (0, 2), 49), (2, 0, (0, 1), (0, 2), 0)]
    w = np.zeros(98)
    w[49 + 3 * 7 + 2] = 2.0
    w[7 + 2] = 1.0
    _, _, once, joint, _ = choose(z, edges, w, z)
    assert once == {0: 1, 1: 0, 2: 0}
    assert joint == {0: 1, 1: 0, 2: 1}
