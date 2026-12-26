import torch

from experiments.structure import predict_height_routing as m


def test_only_the_local_branch_rotates():
    torch.manual_seed(1212)
    net = m.fit.network([3, 2], [0, 2], "height").eval()
    x = torch.randn(8, m.dec.DIM * 4 + m.dec.D)
    z = m.logits(net, x, False)
    q = m.logits(net, x, True)
    assert torch.equal(z, net.net(x))
    assert not torch.allclose(z, q)
    torch.testing.assert_close(q - net.net.global_net(x), net.net.local(x).roll(4, 0))
