import itertools

import networkx as nx
import pytest
from connected_seam_cuts import cuts, divisions, join, piece, unpack, verify
from stitch_topology import contour_key


def table(n, pairs):
    cnt = [0] * n

    def port(i):
        cnt[i] += 1
        return i, cnt[i] - 1

    edges = [(port(i), port(j), q % 2) for q, (i, j) in enumerate(pairs)]
    sizes = {j: s + 2 for j, s in enumerate(cnt)}
    return contour_key(sizes, edges)[0]


def test_cuts_exhaustive():
    pairs = [(0, 1), (1, 2), (2, 3), (1, 3), (1, 3), (3, 4), (4, 0), (2, 2), (4, 5)]
    t = table(6, pairs)
    assert contour_key(*unpack(t)) == (t,)
    g = nx.MultiGraph()
    g.add_edges_from(pairs)
    for n in range(1, 5):
        expected = 0
        for bits in itertools.product((0, 1), repeat=5):
            side = {i + 1 for i, b in enumerate(bits) if b}
            if (
                side
                and nx.is_connected(g.subgraph(side))
                and nx.is_connected(g.subgraph(set(g) - side))
                and sum((i in side) != (j in side) for i, j in pairs) <= n
            ):
                expected += 1
        result = list(cuts(t, n))
        assert expected == len(result)
        for a, b, perm, u, v in result:
            verify(a, b, perm, t)
            assert piece(t, tuple(reversed(u)))[0] == a
            assert piece(t, v)[0] == b


def test_single_and_parallel():
    assert not list(divisions(table(1, [(0, 0)])))
    t = table(2, [(0, 1), (0, 1)])
    assert not list(divisions(t, 1))
    ((a, b, perm, _, _),) = cuts(t, 2)
    verify(a, b, perm, t)
    with pytest.raises(ValueError):
        join(a, b, tuple(reversed(perm)))
    with pytest.raises(ValueError):
        join(a, b, [1, 1])


def test_noncontiguous_panels():
    t = table(4, [(0, 2), (1, 3), (1, 2)])
    assert len(list(cuts(t, 1))) == 3
