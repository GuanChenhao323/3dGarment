import math

import networkx as nx
import numpy as np
import pytest
from factor_panel_matches import factor, minimum


@pytest.mark.parametrize(
    "links",
    [
        [],
        [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)],
        [(0, 0), (1, 1), (0, 1), (0, 1), (0, 2), (1, 2), (3, 4), (4, 5), (3, 5)],
        [(0, 1), (0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)],
        [(0, i) for i in range(1, 6)],
    ],
)
def test_exact(links):
    g = nx.MultiGraph()
    g.add_nodes_from(range(6))
    g.add_edges_from(links)
    rng = np.random.default_rng(122)
    order = rng.permutation(6).tolist()
    h = nx.relabel_nodes(g, dict(enumerate(order)))
    opt = factor(g, list(range(6)), h, list(range(6)))
    brute = list(nx.algorithms.isomorphism.MultiGraphMatcher(g, h).isomorphisms_iter())
    assert opt[-1] == len(brute)
    for _ in range(4):
        c = rng.random((6, 6))
        assert minimum(c, opt) == pytest.approx(
            min(sum(c[i, m[i]] for i in range(6)) for m in brute)
        )


def test_large_resolved():
    g = nx.MultiGraph(nx.star_graph(12))
    plan = factor(g, list(g), g, list(g))
    assert len(plan[2]) == 1 and plan[-1] == math.factorial(12)
    assert minimum(np.ones((13, 13)), plan) == 13
