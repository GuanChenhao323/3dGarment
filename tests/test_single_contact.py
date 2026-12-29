from itertools import combinations

import networkx as nx

from experiments.structure.single_contact import ONE, classify, stripped


def test_star_and_independent_edges():
    star = nx.star_graph(3)
    path = nx.path_graph(4)
    assert classify(star, path) == "pivot"
    assert classify(star, nx.path_graph(3)) == "roster"
    path.add_edge(0, 0)
    assert classify(star, path) == "multiple"
    assert classify(star, stripped(path)) == "pivot"
    path.add_edge(0, 3)
    assert classify(star, stripped(path)) == "multiple"
    assert classify(path, nx.relabel_nodes(path, {0: 9})) == "equal"


def test_exhaustive_anchored_contacts():
    # Distinct loop signatures on the nodes cannot be dropped during edits.
    for a in [nx.path_graph(5), nx.star_graph(4)]:
        a.add_edges_from([(0, 0), (1, 1)])
        pure = set(a.edges()) - set(nx.selfloop_edges(a))
        for x in pure:
            b = a.copy()
            b.remove_edge(*x)
            assert classify(a, b) == "extra" and classify(b, a) == "missing"
            for y in set(combinations(range(5), 2)) - pure:
                c = b.copy()
                c.add_edge(*y)
                t = classify(a, c)
                assert t in ("equal", *ONE)
                if set(x) & set(y):
                    assert t != "replace"


def test_disjoint_replacement_needs_both_ends():
    a = nx.Graph()
    a.add_nodes_from(range(4))
    a.add_edges_from([(0, 0), (1, 1), (0, 1)])
    b = nx.Graph()
    b.add_edges_from([(0, 0), (1, 1), (2, 3)])
    assert classify(a, b) == "replace"
    assert classify(stripped(a), stripped(b)) == "equal"
