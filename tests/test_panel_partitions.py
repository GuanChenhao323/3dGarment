from random import Random

import networkx as nx

from experiments.structure.panel_partitions import solve
from tests.test_panel_quotient import enumerate_maps


def test_independent_partitions():
    rng = Random(170)

    def make(n):
        g = nx.MultiGraph()
        g.add_nodes_from(range(n))
        g.add_edges_from(
            (rng.randrange(n), rng.randrange(n)) for _ in range(rng.randrange(7))
        )
        return g

    for _ in range(120):
        small, big = make(rng.randrange(1, 4)), make(4)
        assert (solve(small, big)[0] == "yes") == enumerate_maps(small, big)
    for _ in range(50):
        g = make(4)
        h = g.copy()
        h.add_edge(2, 4)
        h.add_edge(2, 4)
        h.add_edge(4, 5)
        assert solve(g, h)[0] == "yes"
        assert solve(g, h, limit=0)[0] == "unresolved"


def test_split_and_regroup():
    g = nx.MultiGraph([(0, 1), (1, 2), (1, 2), (2, 2)])
    h = nx.MultiGraph([(0, 1), (1, 3), (1, 2), (3, 2), (2, 2)])
    assert solve(g, h)[0] == "yes"
    h.add_edge(0, 2)
    assert solve(g, h)[0] == "no"
