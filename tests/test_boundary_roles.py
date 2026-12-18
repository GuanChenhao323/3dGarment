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
