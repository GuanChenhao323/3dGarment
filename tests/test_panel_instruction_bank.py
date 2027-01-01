from itertools import product

import numpy as np

from experiments.structure import panel_instruction_bank as b


def test_self_and_cycles():
    assert b.solve({0: (["a", "a"], [(1, 2)])}) is None
    assert b.solve({0: ([], [()])}) == {0: ()}
    for a, d in product(range(1, 8), repeat=2):
        pool = [(1, 0), (0, 1), (0, 0)]
        x = [v for j, v in enumerate(pool) if (a >> j) & 1]
        y = [v for j, v in enumerate(pool) if (d >> j) & 1]
        result = b.solve({0: (["x", "y"], x), 1: (["y", "x"], y)})
        assert (result is not None) == any(v == w[::-1] for v, w in product(x, y))


def test_periodic_rotations():
    port = (None, 1, ("ease", True, 0.1, None))
    other = (None, 0, ("ease", False, 0.05, None))
    key, r = b.cycle([port, other, port, other])
    assert r == [1, 3] and b.cycle([other, port, other, port])[0] == key
    assert b.cycle([]) == ((), [0])


def test_whole_vectors_can_disagree_despite_aligned_values():
    vals = [("ease", 0.05, 100)] * 2
    p = [("ab", ["a", "b"], vals), ("cd", ["a", "b"], vals)]
    data = {
        "ab": (np.array([0, 1]), np.array([[0.04, 0.05], [0.05, 0.04]])),
        "cd": (np.array([0]), np.array([[0.05, 0.05]])),
    }
    r = b.assess(p, data, None)
    assert r["vectors"] == r["separate"] == 1 and not r["joint"]
    z = b.assess(p, data, np.array([True, False]))
    assert not z["separate"] and z["no_value"] == 1
    assert not b.assess([("", [], [])], {}, None)["roles"]
