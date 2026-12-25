"""Compare anchored cuts to exhaustive enumeration and check cut/glue invariants."""

import random
from itertools import combinations

import networkx as nx
from seam_fragments import encode, split

from experiments.structure import connected_blocks as m


def test_cuts():
    rng = random.Random(239)
    for n in range(4, 10):
        for _ in range(4):
            g = nx.gnp_random_graph(n, rng.random(), seed=rng)
            result = list(m.cuts([set(g[i]) for i in range(n)]))
            exact = set()
            for k in range(2, n - 1):
                for t in combinations(range(n), k):
                    anchors = tuple(sorted(nx.node_boundary(g, t)))
                    if len(anchors) in (1, 2) and nx.is_connected(g.subgraph(t)):
                        exact.add((anchors, t))
            assert len(result) == len(exact) and set(result) == exact


def chain(n):
    return encode([4] * n, [(4 * i + 1, 4 * i + 4, i % 2) for i in range(n - 1)])


def test_self_seam_and_two_anchors():
    t = encode(
        [4] * 5,
        [
            (0, 1, 1),
            (2, 4, 1),
            (3, 5, 0),
            (6, 9, 0),
            (8, 12, 1),
            (13, 16, 0),
            (7, 17, 1),
        ],
    )
    keys = m.split_graph(t)
    assert any(len(k) == 2 for k in keys)
    for group in keys.values():
        for _, h, g in group:
            assert m.signature(h) == m.signature(g)
            assert m.identity(m.layout(t)) in {m.identity(r) for r, _ in m.glue(h, g)}


def test_rotation_and_flip():
    a = m.Half((4,), (), (((0, 1), (1, 0), (3, 0)),))
    b = m.Half((4,), (), (((2, 0), (1, 1), (0, 0)),))
    out = list(m.glue(a, b))
    assert len(out) == 1 and out[0][0][1] == ((0, 5, 1), (1, 4, 0), (3, 6, 0))
    assert not list(m.glue(a, m.Half((4,), (), (((0, 1), (1, 1), (3, 0)),))))


def test_budgets_and_unique():
    a = chain(6)
    donors = [(8, chain(7)), (9, chain(7)), (1, chain(5))]
    for mode in ("one", "two", "serial"):
        z = m.proposals(a, donors, mode, 3, 22)
        assert 0 < len(z["items"]) <= 3 and z["trials"] <= 22
        assert all(c["donor"] != 9 for c in z["items"])
        ids = {m.identity(m.layout(split(c["actions"]))) for c in z["items"]}
        assert len(ids) == len(z["items"]) and m.identity(m.layout(a)) not in ids
