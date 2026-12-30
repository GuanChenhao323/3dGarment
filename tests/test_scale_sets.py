import itertools

import numpy as np
import pytest
import torch

from experiments.structure import scale_sets as m


def test_grid_codes():
    a = m.accept_matrix([0, 1, 5, 2**31, 2**32 - 1])
    assert a.shape == (5, 32) and a.sum(1).tolist() == [0, 1, 2, 1, 32]
    assert a[3, -1] == 1 and a[2, 2] == 1
    assert m.choose(np.log([0.6, 0.4]), [np.zeros((2, 32))]) == ((0,), 0)


def test_joint_scale_decision_matches_enumeration():
    rng = np.random.default_rng(87)
    for rep in range(15):
        q = rng.dirichlet(np.ones(4))
        sets = m.accept_matrix([0, 1, 3, 5, 10, 12, 6])
        p = [rng.dirichlet(np.ones(7), 4) @ sets for _ in range(4)]
        joint, _ = m.choose(np.log(q), p)
        marg, _ = m.choose(np.log(q), p, True)

        def score(ix, q=q, p=p):
            return q @ np.prod([s[:, k] for k, s in zip(ix, p, strict=True)], axis=0)

        paths = itertools.product(range(4), repeat=4)
        assert score(joint) == pytest.approx(max(map(score, paths)), abs=1e-11)
        assert marg == tuple(np.argmax(q @ s) for s in p)


def test_masked_loss_and_empty_design():
    w = torch.tensor(
        [[0.3, 0.2, 0.1, 0.4], [0.25, 0.25, 0.25, 0.25]], dtype=torch.double
    ).log()
    p = torch.tensor(
        [
            [[0.8, 0.2], [0.4, 0.6], [0.7, 0.3], [0.2, 0.8]],
            [[0.1, 0.9], [0.7, 0.3], [0.5, 0.5], [0.8, 0.2]],
        ],
        dtype=torch.double,
    ).log()
    labels = torch.tensor([[0, 1], [0, 0]])
    out = w, p, torch.tensor([0, 0]), torch.tensor([0, 1])
    a, b = p[0, :, 0].exp(), p[1, :, 1].exp()
    q = w[0].exp()
    torch.testing.assert_close(m.loss(out, labels, False), -(q @ (a * b)).log() / 2)
    torch.testing.assert_close(
        m.loss(out, labels, True), -((q @ a) * (q @ b)).log() / 2
    )
    net = m.Sets(3, 2, 5, 2)
    empty = net(torch.ones(1, 3), torch.ones(1, 2), torch.empty(1, 0, dtype=torch.long))
    assert empty[1].shape == (0, 4, 2)
