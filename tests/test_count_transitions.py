import numpy as np

from experiments.structure.count_transitions import components, learn, rank


def test_separate_actions_and_roster_filter():
    keys = [("a",), ("b",), ("a", "b"), ("a", "a"), ("c", "c"), ("c",)]
    u = [1, 1, 1, 0, 0, 1]
    v = [1, 1, 2, 1, 1, 1]
    bank = learn(keys, np.array([u, v, u, [1, 0, 0, 1, 0, 1]]))
    assert [len(bank[k]) for k in ("single", "connected", "whole")] == [6, 4, 2]
    vals = {(i, j): -j for i in range(2, 5) for j in range(3)}
    assert rank(bank["connected"], keys, {"a", "b"}, u, vals) == [
        ((2, 1, 2), (3, 0, 1))
    ]
    assert rank(bank["whole"], keys, {"a", "b"}, u, vals) == []
    assert len(rank(bank["whole"], keys, {"a", "b", "c"}, u, vals)) == 1
    assert rank(bank["whole"], keys, {"a", "b", "c"}, [1, 1, 1, 0, 1, 1], vals) == []


def test_transitive_connection_and_ties():
    keys = [("b", "c"), ("a", "b"), ("c", "d"), ("d", "e")]
    changes = tuple((j, 0, 1) for j in range(4))
    assert list(components(keys, changes)) == [changes]
    candidates = [(e,) for e in reversed(changes)]
    val = {(j, b): 0 for j in range(4) for b in range(2)}
    assert rank(candidates, keys, set("abcde"), [0] * 4, val) == sorted(candidates)
