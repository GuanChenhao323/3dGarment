import numpy as np
import torch

from experiments.structure import draft_role_graphs as g
from experiments.structure import fit_draft_roles as f


def test_order_and_swap():
    xy = np.array([[0.0, 0.0], [0, 3], [4, 3], [4, 0], [1, 2], [1, 0], [2, 0.0]])
    a = np.array([0, 5, 1, 4, 2, 6])
    x, adj, z = g.geometry(xy, [4, 3], a, np.zeros(6, int), np.zeros((6, 4)), [0, 1, 1])
    assert adj.tolist() == [[4, 2], [3, 5], [0, 4], [5, 1], [2, 0], [1, 3]]
    np.testing.assert_allclose(z[0], [3.0, 1.0])
    t, u = torch.from_numpy(x), torch.from_numpy(adj)
    for on in (True, False):
        net = f.Reader(on)
        flip = torch.arange(6) ^ 1
        first = net(t, u)
        second = net(t[flip], u[flip] ^ 1)
        for m, n in zip(first, second, strict=True):
            torch.testing.assert_close(m[:, [0, 2, 1, 4, 3, 6, 5]], n)
        if not on:
            torch.testing.assert_close(first[0], net(t, torch.zeros_like(u))[0])


def test_sliced_training():
    ids, delta = f.batch(np.array([2, 0]), np.array([0, 6, 8, 12]))
    assert ids.tolist() == [8, 9, 10, 11, 0, 1, 2, 3, 4, 5]
    assert torch.equal(ids - delta, torch.arange(10))
    scores = torch.randn(3, 7, requires_grad=True)
    v = f.loss(scores, torch.zeros_like(scores), torch.zeros(3, 2))
    assert torch.isfinite(v)
    v.backward()
