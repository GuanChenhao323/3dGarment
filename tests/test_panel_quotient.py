from itertools import product
from random import Random

import networkx as nx

from experiments.structure.panel_quotient import search


def enumerate_maps(s, t):
    for mapping in product(s, repeat=len(t)):
        if set(mapping) != set(s):
            continue
        if any(
            not nx.is_connected(
                t.subgraph([i for i, v in enumerate(mapping) if v == j])
            )
            for j in s
        ):
            continue
        if all(
            s.number_of_edges(i, j)
            == sum(
                sorted((mapping[u], mapping[v])) == [i, j] and (i != j or u == v)
                for u, v in t.edges()
            )
            for i in s
            for j in s
            if i <= j
        ):
            return True
    return False


def test_surjections():
    rng = Random(410)

    def make(n):
        g = nx.MultiGraph()
        g.add_nodes_from(range(n))
        g.add_edges_from(
            (rng.randrange(n), rng.randrange(n)) for _ in range(rng.randrange(7))
        )
        return g

    for _ in range(90):
        a, b = make(rng.randrange(1, 4)), make(4)
        assert (search(a, b)[0] == "yes") == enumerate_maps(a, b)


def test_bundle_and_self_seam():
    a = nx.MultiGraph([(0, 0), (0, 1), (0, 1)])
    b = nx.MultiGraph([(0, 0), (0, 1), (0, 1), (1, 2), (0, 2)])
    assert search(a, b)[0] == "yes"
    assert search(a, b, limit=0)[0] == "unresolved"
    b.add_edge(1, 1)
    assert search(a, b)[0] == "loops"
    b.add_node(3)
    assert search(a, b)[0] == "components"
