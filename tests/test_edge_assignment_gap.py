from itertools import permutations, product

import numpy as np
import pytest
from edge_assignment_gap import block_assignment, hits, measure
from match_witness import total


def injections(a, b):
    if a > b:
        return [tuple((j, i) for i, j in p) for p in injections(b, a)]
    return [tuple(enumerate(cols)) for cols in permutations(range(b), a)]


def test_exhaustive_parallel_loop_and_rectangular():
    rng = np.random.default_rng(1212)
    mapping = {0: 1, 1: 0}
    gen = [((0, 0), (0, 1)), ((0, 2), (1, 0)), ((0, 3), (1, 1))]
    ref = [((1, 2), (1, 4)), ((1, 3), (0, 0)), ((0, 1), (1, 0))]
    for _ in range(6):
        c = {1: rng.uniform(size=(4, 5)), 0: rng.uniform(size=(3, 2))}

        def cost(p, c=c):
            return sum(total(d, p[k]) for k, d in c.items())

        best = block_assignment(c, gen, ref, mapping)
        assert hits(best, gen, ref, mapping) == 3
        feasible = [
            cost({0: x, 1: y})
            for x, y in product(injections(3, 2), injections(4, 5))
            if hits({0: x, 1: y}, gen, ref, mapping) == 3
        ]
        assert cost(best) == pytest.approx(min(feasible))


def test_panel_tie_alone_is_insufficient():
    a = [((0, 0), (1, 1))]
    b = [((0, 1), (1, 0))]
    edge = lambda p, q: np.array([[0.0, 2.0], [3.0, 0.0]])
    z = measure([0, 1], [0, 1], np.zeros((2, 2)), edge, a, b)
    assert z["matched"] == 0 and z["ties"] == 2 and z["edge_gap"] == 0
    z = measure([0, 1], [0, 1], np.eye(2) * -1 + 1, edge, a, b)
    assert z["panel_gap"] == 0 and z["ties"] == 1 and z["edge_gap"] == 10
    assert (
        measure([0, 1], [0, 1], np.zeros((2, 2)), edge, a, b, limit=1)["limited"] == 1
    )


def test_panel_gap_and_loop_orientation():
    a = [((0, 0), (0, 1))]
    b = [((1, 1), (1, 0))]
    z = measure(
        [0, 1], [0, 1], np.ones((2, 2)) - np.eye(2), lambda p, q: 1 - np.eye(2), a, b
    )
    assert not z["original"] and z["matched"] == 0
    assert z["panel_gap"] == 2 and z["edge_gap"] == 0
