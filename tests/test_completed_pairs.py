import torch
from anonymous_pattern import context
from train_completed_pairs import examples, loss, paired
from train_joint_assignment import nll
from train_pair_readout import Relation
from train_part_aux import states
from train_port_stream import Plan


def test_causal_addresses_and_detach():
    t = [7, 6, 8, 3, 9, 9, 9, 2]
    ix, o = paired(t)
    assert {a: idx for a, idx in zip(o.tolist(), ix.tolist(), strict=True)} == {
        0: [7, 1],
        1: [2, 6],
        2: [5, 3],
    }
    a = torch.tensor([[z, *s[:3]] for z, s in zip(t, context(t), strict=True)])
    y = torch.tensor([[3.0, 0.15], [0.0, 0.0], [2.0, 0.1]] + [[0.0, 0.0]] * 5)
    batch = examples([a], y)
    x = torch.randn(1, 16)
    net = Plan(16).eval()
    head = Relation()
    main = nll(net.next_event(states(net, x, a[None])), a[None, :, 0])
    v = net.action.weight
    grad = torch.autograd.grad(main, v)[0]
    for m in ("detached", "joint"):
        val, _ = loss(net, head, x, batch, m)
        d, h = torch.autograd.grad(val, (v, next(head.parameters())))
        assert torch.equal(grad, d) == (m == "detached")
        assert torch.isfinite(h).all() and h.abs().sum() > 0
