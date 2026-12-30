from itertools import combinations, permutations, product
from pathlib import Path

import pytest

from experiments.structure.occupancy_distance import witness


def test_minimum(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from stitch_topology import contour_key

    sizes = {"a": 3, "b": 4}
    slots = [(k, i) for k, n in sizes.items() for i in range(n)]
    source = (sizes, [(("b", 0), ("b", 1), 1), (("a", 0), ("b", 2), 0)])
    occupied = {("b", 0), ("b", 1), ("a", 0), ("b", 2)}

    def key(s, links, exact):
        if exact:
            return contour_key(s, links)
        order = {
            k: sorted(i for x, y, _ in links for p, i in (x, y) if p == k) for k in s
        }

        def compact(u):
            k, j = u
            return k, order[k].index(j)

        return contour_key(
            {k: max(1, len(v)) for k, v in order.items()},
            [(compact(a), compact(b), f) for a, b, f in links],
        )

    for exact in (False, True):
        costs = {}
        examples = {}
        for edges in combinations(slots, 4):
            for a, b, c, d in permutations(edges):
                for f, g in product((0, 1), repeat=2):
                    links = [(a, b, f), (c, d, g)]
                    k = key(sizes, links, exact)
                    costs[k] = min(costs.get(k, 10), len(set(edges) ^ occupied))
                    examples[k] = links
        for k, v in examples.items():
            w = witness(source, (sizes, v), exact)
            assert w["cost"] == costs[k]
            assert key(sizes, w["links"], exact) == k


def test_restrictions():
    s = ({"a": 3, "b": 3}, [])
    t = ({"x": 4, "y": 3}, [(("x", 0), ("x", 2), 1)])
    assert witness(s, t, True) == "sizes"
    assert witness(s, t, False)["add"] == 2
    assert witness(t, s, False)["drop"] == 2
    assert witness(s, ({"a": 3}, []), False) == "panels"
    full = (t[0], t[1] + [(("x", 1), ("x", 3), 1)])
    assert witness(s, full, False) == "capacity"
    with pytest.raises(ValueError):
        witness(s, (t[0], t[1] * 2), True)


def test_reversal_is_not_rotation():
    def make(pos):
        return ({"a": 7, "b": 3}, [(("a", i), ("b", j), 0) for j, i in enumerate(pos)])

    s, t = make([0, 1, 3]), make([0, 4, 6])
    assert witness(s, t, False)["cost"] == 0
    assert witness(s, t, True)["cost"] == 2
