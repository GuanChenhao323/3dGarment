from itertools import product

import numpy as np
from panel_role_projection import (
    COST,
    distance,
    edge_cost,
    inventory,
    menus,
    project,
    support,
    tied,
)


def test_rotated_and_reversed_operands():
    data = ({"a": 3, "b": 4}, [(("a", 1), ("b", 2), 1)])
    bank = inventory([(*data, [["ease", 0, 0.1]]), (*data, [0])])
    states, links = menus(({"y": 4, "x": 3}, [(("y", 0), ("x", 2), 1)]), bank, 1)
    assert states == [[(2, -1, -1, -1)], [(-1, -1, 1)]]
    assert distance(states, links, [2]) == 0
    assert distance(states, links, [1]) == 2
    st, _ = menus(data, bank, 4)
    assert distance(st, [((0, 1), (1, 2))], [4]) == 0


def test_exact_projection():
    rng = np.random.default_rng(1)
    for _ in range(12):
        states = [rng.integers(0, 5, (m, 4)).tolist() for m in (2, 4, 3, 1)]
        links = [
            ((0, 0), (0, 1)),
            ((1, 0), (0, 2)),
            ((0, 3), (1, 1)),
            ((1, 2), (2, 0)),
            ((2, 1), (3, 1)),
        ]
        z = rng.normal(size=(len(links), 5))
        factors = support(states, links)
        ids, proof = project(states, factors, z)
        best = max(
            sum(
                float((row - c[tuple(x[j] for j in keys)]).max())
                for (keys, c), row in zip(factors, z, strict=True)
            )
            for x in product(*(range(len(s)) for s in states))
        )
        assert abs(best - proof["objective"]) < 1e-9
        assert (
            abs(
                best
                - (
                    z[np.arange(len(links)), ids].sum()
                    - COST * distance(states, links, ids)
                )
            )
            < 1e-9
        )
        assert (z - edge_cost(states, links)).max(axis=1).sum() >= best - 1e-9


def test_correlation_not_endpoint_marginals():
    s = [[(0, 0), (1, 1)], [(-1, -1)]]
    l = [((0, 0), (1, 0)), ((0, 1), (1, 1))]
    z = tied([[2, 0, -1, -5, -6], [0, 0.25, -1, -5, -6]])
    assert (z - edge_cost(s, l)).argmax(1).tolist() == [0, 1]
    assert project(s, support(s, l), z)[0].tolist() == [0, 0]
    assert tied([[0, 4, 4, 1, 2]]).argmax(1).tolist() == [0]
