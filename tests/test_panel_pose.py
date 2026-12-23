import itertools
from types import SimpleNamespace

import numpy as np

from experiments.structure import signed_panels as alg


def test_minimum_matches_brute_force():
    rings = {k: range(2) for k in "abcdef"}
    a = alg.geom.port_system(rings, [(("a", 0), ("b", 0), 1), (("c", 0), ("d", 0), 1)])
    r = np.random.default_rng(1212)
    costs = {(p, q): float(r.random()) for p in rings for q in rings}
    m, edges = alg.minimum(a, a, costs)
    assert alg.geom.signed(a, a, m, edges)
    possible = []
    for perm in itertools.permutations(rings):
        d = dict(zip(rings, perm, strict=True))
        if alg.feasible(a, a, d):
            possible.append(sum(costs[k, v] for k, v in d.items()))
    assert len(possible) == 16
    assert np.isclose(sum(costs[k, v] for k, v in m.items()), min(possible))


def test_flips_and_self_stitch():
    rings = {k: range(4) for k in "ab"}
    s = alg.geom.port_system(rings, [(("a", 0), ("a", 2), 0), (("b", 0), ("b", 2), 1)])
    costs = {(p, q): int(p == q) for p in rings for q in rings}
    assert alg.minimum(s, s, costs)[0] == {"a": "a", "b": "b"}
    assert not alg.feasible(s, s, {"a": "b", "b": "a"})


def test_body_placement():
    panel = SimpleNamespace(
        placement={"translation": [20, 30, 5], "rotation": [0, 180, 0]}
    )
    center, n = alg.pose(panel, [5, 4])
    np.testing.assert_allclose(center, [15, 34, 5])
    np.testing.assert_allclose(n, [0, 0, -1], atol=1e-10)
