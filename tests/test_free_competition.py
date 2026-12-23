"""Compare fixed-panel signed correspondence with explicit permutations."""

import itertools

import numpy as np

from experiments.structure import sewn_mapping as m


def test_exhaustive_rotations_and_flips():
    rng = np.random.default_rng(123)
    panels = {"a": "a", "b": "b"}
    cycles = {"a": range(5), "b": range(4)}

    def build(f):
        return m.port_system(
            cycles, [(("a", i + 1), ("b", i), v) for i, v in enumerate(f)]
        )

    for f, g in (
        ((0, 0, 0), (0, 0, 0)),
        ((0, 1, 0), (1, 0, 0)),
        ((1, 0, 0), (1, 1, 0)),
    ):
        a, b = build(f), build(g)
        cost = {(x, y): float(rng.random()) for x in a[2] for y in b[2]}
        opt = m.optimum(a, b, panels, cost)
        candidates = []
        for p, q in itertools.product(
            *(itertools.permutations(b[0][k]) for k in panels)
        ):
            d = dict(zip(a[0]["a"] + a[0]["b"], p + q, strict=True))
            if m.signed(a, b, panels, d):
                candidates.append(sum(cost[t] for t in d.items()))
        assert (opt is None) == (not candidates)
        if candidates:
            assert np.isclose(sum(cost[t] for t in opt.items()), min(candidates))


def test_disconnected_loops_and_isolated():
    cycles = {"a": range(2), "b": range(3), "u": range(2)}
    a = m.port_system(cycles, [(("a", 0), ("a", 1), 1), (("b", 0), ("b", 2), 0)])
    d = {(u, v): int(u == v) for u in a[2] for v in a[2]}
    opt = m.optimum(a, a, {k: k for k in cycles}, d)
    assert opt == {u: v for u, (v, _) in a[2].items()}
    assert m.optimum(a, a, {"a": "b", "b": "a", "u": "u"}, d) is None


def test_edge_competition():
    def p(x):
        return np.array([[x, 0], [x, 1]], float)

    # A free edge is closer to the single receiving port.
    u, v, w = p(3), p(0), p(1)
    left = {0: [(0, u)], 1: [(0, u), (1, v)], 2: [(0, u), (1, v), (1, p(0.5))]}
    right = {k: [(0, w)] for k in range(3)}
    z, c = m.edge_maps(left, right, {0}, {0})
    assert z["original"] == [] and z["sewn"] == [(0, 0)]
    assert c[0, 0] > 0
