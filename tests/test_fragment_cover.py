import random
from itertools import combinations

import pytest
from fragment_cover import Layout, bits, graph, partition, verify


def example(n, links):
    sizes = dict.fromkeys(range(n), 3)
    next_edge = dict.fromkeys(range(n), 0)
    seams = []
    for i, j in links:
        a = (i, next_edge[i])
        next_edge[i] += 1
        b = (j, next_edge[j])
        next_edge[j] += 1
        seams.append((a, b, True))
    for k, v in next_edge.items():
        sizes[k] = max(3, v)
    return sizes, seams


def test_all_connected_subsets():
    rng = random.Random(100)
    for n in range(1, 8):
        for _ in range(12):
            links = [
                (i, j)
                for i in range(n)
                for j in range(i, n)
                for _ in range(rng.choice([0, 0, 0, 1, 2]))
            ]
            layout = Layout(graph(example(n, links), ops=[0] * len(links)))
            for width in (0, 1, 2, 4):
                want = []
                for m in range(1, 1 << n):
                    seen = m & -m
                    for _ in range(n):
                        for k in bits(seen):
                            seen |= layout.adj[k] & m
                    cut = sum(((m >> i) ^ (m >> j)) & 1 for i, j in links)
                    if seen == m and cut <= width:
                        want.append(m)
                assert sorted(layout.fragments(width)) == want


def test_partition_matches_exhaustion():
    rng = random.Random(8)
    for _ in range(60):
        options = set(rng.sample(range(1, 32), 9))
        k = next(
            (
                n
                for n in range(1, 6)
                if any(
                    sum(v.bit_count() for v in c) == 5 and sum(c) == 31
                    for c in combinations(options, n)
                )
            ),
            None,
        )
        result = partition(31, options)
        assert (len(result) if result else None) == k


def test_role_and_join():
    d = example(4, [(0, 1), (1, 2), (2, 3), (3, 3)])
    a = Layout(graph(d, ops=[0, ("ease", 1, 0.2), 0, 0]))
    b = Layout(graph(d, ops=[0, ("ease", 0, 0.1), 0, 0]))
    assert partition(15, {3, 4, 8}) == (3, 4, 8)
    plan = []
    for m in (3, 12):
        assert a.code(m, False)[0] == b.code(m, False)[0]
        assert a.code(m, True)[0] != b.code(m, True)[0]
        order = a.code(m, True)[1]
        plan.append((0, order, order))
    verify(a, [a.table], plan, True, 1)
    with pytest.raises(ValueError):
        verify(a, [b.table], plan, True, 1)
    with pytest.raises(ValueError):
        verify(a, [a.table], plan, True, 0)
    with pytest.raises(ValueError):
        verify(a, [a.table], plan[:1], True, 1)


def test_name_rotation_and_parallel():
    d = example(3, [(0, 1), (0, 1), (2, 2)])
    _s, t = d

    def rename(q):
        return (str(2 - q[0]), (q[1] + 1) % 3)

    e = ({str(k): 3 for k in range(3)}, [(rename(a), rename(b), f) for a, b, f in t])
    x, y = [Layout(graph(r, ops=[0] * 3)) for r in (d, e)]
    assert x.code(3, True)[0] == y.code(6, True)[0]
    assert set(x.fragments(1)) == {3, 4}
