import torch
from train_receiver import WIDTH, Receiver, auxiliary, pack


def test_receiver_orientation_and_mask():
    s = torch.tensor([[1.0, 2.0], [1.0, 3.0], [10.0, 10.0]])
    a = torch.tensor([[0.2, 0.0], [0.0, 0.4], [9.0, 9.0]])
    y = torch.tensor([[3.0, 0.2], [4.0, 0.4], [0.0, 0.0]])
    size = 120 * torch.tensor([[5.0, 1.0], [3.0, 1.0], [1.0, 1.0]]).exp()
    assert auxiliary(s, a, y, size) < 1e-10
    assert auxiliary(s, a, y, size.flip(1)) > 0
    assert auxiliary(s, a, y * 0, size) == 0


def test_shared_route_only_uses_incident_ports():
    net = Receiver()
    x = torch.zeros(5, WIDTH)
    x[:, :98] = torch.randn(5, 98)
    idx = torch.tensor([[0, 1], [3, 4]])
    out = []
    net.vertex.register_forward_pre_hook(lambda _, args: out.append(args[0]))
    logits = torch.zeros(1, 10)
    _, s, a = net(x, idx, logits, True)
    _, s2, a2 = net(x, idx.flip(0), logits, False)
    assert torch.allclose(s, s2.flip(1)) and torch.allclose(a, a2.flip(1))
    z = out[0]
    assert torch.equal(out[1], x)
    assert torch.equal(z[2], x[2])
    assert torch.equal(z[:, 98:120], x[:, 98:120]) and torch.equal(
        z[:, 127:149], x[:, 127:149]
    )
    assert torch.equal(z[idx[:, 0], 149:], z[idx[:, 1], 120:127])
    assert torch.allclose(z[idx[:, 0], 150], s[0] / 5)


def test_position_gradient_reaches_only_shared_readout():
    net = Receiver()
    torch.nn.init.normal_(net.vertex.net[-1].weight, std=0.1)
    for shared in (True, False):
        net.zero_grad(set_to_none=True)
        xy, *_ = net(
            torch.randn(4, WIDTH),
            torch.tensor([[0, 1], [2, 3]]),
            torch.zeros(1, 10),
            shared,
        )
        xy.sum().backward()
        grad = net.readout[-1].weight.grad
        assert (grad is not None and bool(grad.abs().max() > 0)) == shared


def test_batch_preserves_incidence():
    r = [torch.zeros(4, 1)] * 7
    r[2] = torch.tensor([[0, 1], [3, 0]])
    assert pack([r, r])[2].tolist() == [[0, 1], [3, 0], [4, 5], [7, 4]]


def test_zero_length_only_for_non_gathers():
    import pytest

    z = torch.zeros(1, 2)
    assert auxiliary(z, z, z, z) == 0
    with pytest.raises(ValueError, match="Degenerate"):
        auxiliary(z, z, torch.tensor([[3.0, 0.2]]), z)
