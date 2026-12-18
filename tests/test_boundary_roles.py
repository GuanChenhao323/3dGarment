import numpy as np
import torch
from anonymous_pattern import CLOSE, END, NEXT, OPEN
from train_boundary_roles import aliases, annotate


def test_role_reversal_and_dart():
    keys = [("a",), ("b",), ("a", "a"), ("a", "b")]
    opts = [(1, 1, 1), (1,), ((0, 1, 0),), ((2, 0, 2),)]
    tokens = np.array([OPEN, CLOSE, OPEN + 2, NEXT, CLOSE, END])
    labels = np.zeros((6, 2))
    labels[0] = [2, 0.04]
    labels[2] = [3, 0.4]
    z = {k: v for k, v, _ in annotate(keys, opts, tokens, labels)}
    assert z == {("a",): (2, 1, 4), ("b",): (3,), ("a", "a"): (2,), ("a", "b"): (3,)}


def test_aliases_preserve_parents():
    w, t = aliases([2, 1], {"a": [[0], [1], [1], [2]], "b": [[0], [1], [2], [2], [2]]})
    assert w == [3, 3]
    assert t["latent"].tolist() == [0, 1, 1, 2, 2, 2]
    for k, p in (("a", [0, 1, 1, 2]), ("b", [0, 1, 2, 2, 2])):
        assert torch.equal(torch.tensor(p)[t[k]], t["latent"])


def test_role_constraint_changes_optimum_and_preserves_direction():
    from plan_boundary_roles import RoleSearch

    keys = [("a",), ("b",), ("a", "b")]
    vocab = [[(), (1, 0, 0)], [(), (1, 0, 0)], [(), ((0, 0, 2),)]]
    menu = [
        [0, [], [], 0],
        [1, [4], [], 4],
        [2, [], [], 0],
        [3, [3], [], 4],
        [4, [], [], 0],
        [5, [0], [0.0], 10],
        [5, [3], [0.4], 4],
    ]
    solver = RoleSearch(keys, vocab, menu)
    z = [0.0, 5.0, 0.0, 5.0, 0.0, 6.0, 5.0]
    loose = solver.solve(z, False)
    strict = solver.solve(z, True)
    assert loose["conflicts"] == 2 and loose["operations"] == [0]
    assert strict["conflicts"] == 0 and strict["operations"][0][:2] == ["gather", 0]
    assert strict["fine"] == loose["fine"] + 1
    assert strict["picks"] == loose["picks"] == [1, 1, 1]
    assert solver.solve(z, False) == loose
