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
