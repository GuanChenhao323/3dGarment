import numpy as np
import torch
from propose_bundle_graphs import Search
from train_incident import Fields, training


def test_log_marginal_and_gradients_against_direct_sum():
    d = [[[0, 2, 3], [[0, 0, 0], [1, 1, 0], [1, 0, 0], [2, 1, 0]]], [[1], [[0], [1]]]]
    f = Fields(d)
    z = torch.tensor(
        [[1.0, 0.0, -1.0, 0.5, 2.0, 1.0], [2.0, 1.0, 1.0, 0.0, 2.0, 2.0]],
        dtype=torch.double,
        requires_grad=True,
    )
    for joint in (True, False):
        cost = f.cost(z, joint)
        direct = []
        for logits, (_, a) in zip(z.split(f.width, dim=1), d, strict=True):
            p = logits.softmax(1)
            for i, x in enumerate(a):
                direct.append(
                    -p[:, i].log()
                    if joint
                    else -torch.stack(
                        [
                            p[:, np.array(a)[:, j] == v].sum(1).log()
                            for j, v in enumerate(x)
                        ]
                    ).mean(0)
                )
        exact = torch.stack(direct, 1)
        assert torch.allclose(cost, exact)
        for values in [cost, exact]:
            assert torch.isfinite(values).all()
        assert torch.allclose(
            torch.autograd.grad(cost.sum(), z)[0],
            torch.autograd.grad(exact.sum(), z)[0],
        )


def test_joint_matches_standard_loss_including_absence_and_loops():
    s = Search(
        [("a",), ("b",), ("a", "a"), ("a", "b")],
        [
            [(), (1, 1, 0), (1, 0, 0)],
            [(), (1, 0, 0)],
            [(), ((0, 1, 0),)],
            [(), ((0, 0, 1),)],
        ],
    )
    ids = np.array([[1, 3, 6, 7], [2, 4, 5, 8]])
    ctx, y = training(s, ids)
    f = Fields(ctx.patterns)
    assert f.width == [2, 2]
    assert ctx.patterns[0][0].tolist() == [0, 2, 3]
    net = f.model(3).eval()
    x = torch.ones(2, 3)
    assert torch.allclose(
        net.loss(x, y), f.cost(net.net(x), True).gather(1, y).sum(1).mean()
    )
    z = torch.tensor([[1000.0, -1000.0, -3000.0, 1000.0]])
    assert torch.isfinite(f.cost(z, False)).all()
