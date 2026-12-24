from collections import Counter
from itertools import permutations, product
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.structure import stitch_f1_loss as f


def graph(edges):
    seen = Counter()

    def port(i):
        seen[i] += 1
        return (i, seen[i])

    return [SimpleNamespace(a=port(a), b=port(b), flip=s) for a, b, s in edges]


def test_sort_and_fixed_bounds():
    a = graph([(0, 1, 0), (0, 2, 0), (0, 0, 0)])
    b = graph([(1, 2, 1), (0, 2, 1), (2, 2, 0)])
    for p in permutations(range(3)):
        m = dict(enumerate(p))
        _, best, v = f.bounds(a, b, m)
        assert best == 3 and v <= best
    assert f.bounds(a, b, {0: 1, 1: 2, 2: 0}) == [3, 3, 1]
    with pytest.raises(ValueError):
        f.bounds(a, b, {0: 1, 1: 1})


def test_maximum_by_exhaustive_port_maps():
    a = graph([(0, 1, 0), (1, 0, 1), (1, 1, 1)])
    b = graph([(2, 3, 0), (2, 3, 0), (3, 3, 1)])
    for signed in (False, True):
        total, w = f.capacity(a, b, {0: 2, 1: 3}, signed)
        assert total == (2 if signed else 3)

        def key(i, j, flip, signed=signed):
            return frozenset([i, j]), flip if signed else 0

        ref = {key(t.a, t.b, t.flip) for t in b}

        def score(m, ref=ref, key=key):
            return sum(
                key(m[t.a], m[t.b], t.flip) in ref for t in a if t.a in m and t.b in m
            )

        assert score(w) == total
        slots = [
            [(k, i + 1) for i in range(n)] for k, n in [(0, 2), (1, 4), (2, 2), (3, 4)]
        ]
        assert (
            max(
                score(dict(zip(slots[0] + slots[1], u + v, strict=True)))
                for u, v in product(permutations(slots[2]), permutations(slots[3]))
            )
            == total
        )
    assert f.capacity(a, b, {1: 3}, True)[0] == 1


def test_partition():
    np.testing.assert_array_equal(f.losses(None, "plain"), [1, 0, 0, 0, 0, 0])
    x = {"plain": {"levels": [5, 4, 3, 2, 1]}, "total": 12}
    np.testing.assert_allclose(f.losses(x, "plain"), [0] + [1 / 6] * 5)
    with pytest.raises(ValueError):
        f.ports(graph([(1, 0, 0)]) * 2)
