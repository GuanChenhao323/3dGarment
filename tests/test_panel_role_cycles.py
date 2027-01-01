from itertools import product

import numpy as np
from propose_bundle_graphs import Search

from experiments.structure.panel_role_cycles import Domain, role, select


def test_endpoints_are_complementary():
    assert [[role(i, j) for j in (0, 1)] for i in range(7)] == [
        [0, 0],
        [1, 2],
        [2, 1],
        [3, 4],
        [4, 3],
        [3, 4],
        [4, 3],
    ]


def test_cyclic_sequence_controls_two_separate_bundles():
    d = Search(
        [("a",), ("b",), ("c",), ("a", "b"), ("a", "c")],
        [
            [(), (1, 1, 0)],
            [(), (1, 0, 0)],
            [(), (1, 0, 0)],
            [(), ((0, 0, 0),)],
            [(), ((1, 0, 1),)],
        ],
    )
    variants = [([0], [0.0], 1), ([3], [0.2], 1)]
    bank = [[]] * 7 + [variants, [], variants]
    labels = np.array([[1, 3, 5, 7, 10], [1, 3, 5, 8, 11]])
    domains = [Domain(d, bank, labels, b) for b in (False, True)]
    raw = np.array([0.0, 10, 0, 10, 0, 10, 0, 15, 0, 0, 3, 9])
    merged = np.array([0.0, 10, 0, 10, 0, 10, 0, 15, 0, 9])
    plans, cost = select(domains, raw, merged, np.array([1, 3, 5, 7, 9]))
    assert domains[1].violations(plans["shape"][0]) == 1
    for k in ("joint", "late", "counts"):
        assert np.array_equal(plans[k][0], labels[0])
    assert cost[plans["joint"][0]].sum() == 6


def test_milp_agrees_with_exhaustive_at_fixed_stitch_count():
    d = Search(
        [("a",), ("a", "a")],
        [[(), (1, 1, 0), (1, 1, 1, 1)], [(), ((0, 1, 0),), ((0, 1, 0), (2, 3, 0))]],
    )
    bank = [[]] * 4 + [[([0], [0.0], 1), ([1], [0.01], 1)], [([0, 0], [0.0, 0.0], 1)]]
    domain = Domain(d, bank, np.array([[1, 4], [1, 5], [2, 6]]), True)
    for budget in (1, 2, 3):
        for cost in np.random.default_rng(88).random((4, 7)) * 13:
            ids, status, _ = domain.solve(cost, totals=[1, budget])
            ok = [
                list(u)
                for u in product(range(3), range(3, 7))
                if list(u) in ([1, 4], [1, 5], [2, 6])
                and domain.qty[1, list(u)].sum() == budget
            ]
            if ok:
                assert cost[ids].sum() == min(cost[u].sum() for u in ok)
            else:
                assert ids is None and status == "infeasible"
