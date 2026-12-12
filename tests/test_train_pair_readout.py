import pytest

torch = pytest.importorskip("torch")
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN
from predict_anonymous import trajectory
from train_pair_readout import Relation, addresses, encode, inputs, objective
from train_serial_plain import Plain

T = [OPEN + 2, OPEN, FREE, NEXT, CLOSE + 1, FREE, CLOSE, END]


def test_addresses_and_mask():
    idx = addresses(T)
    assert {tuple(r) for r in idx.tolist()} == {(4, 0, 0), (1, 6, 1)}
    h = torch.ones(len(T), 96)
    masked = inputs(h, idx, True)
    assert masked.sum() == 2 * 96 and inputs(h, idx, False).sum() == 4 * 96
    for a, (i, j, k) in zip(masked, idx.tolist(), strict=True):
        assert torch.equal(a[0 if i == k else 1], h[k])
    with pytest.raises(ValueError):
        addresses(T[:-1])


def test_role_swap_exact():
    net = Relation()
    x = torch.randn(10, 2, 96)
    s = net(x)
    rev = net(x.flip(1))
    torch.testing.assert_close(
        rev, s[:, [0, 2, 1, 4, 3, 5, 7, 6, 9, 8]], atol=0, rtol=0
    )
    y = torch.tensor([[k, 0.12] for k in (0, 1, 2, 3, 4) * 2])
    yy = y.clone()
    yy[:, 0] = torch.tensor([0, 2, 1, 4, 3] * 2)
    a, _ = objective(s, y)
    b, _ = objective(rev, yy)
    torch.testing.assert_close(a, b)
    a.backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters())


def test_no_geometry_gradient():
    net = Plain(48).eval()
    h, _, _ = encode(
        net, torch.randn(1, 48), trajectory(T)[None], torch.tensor([len(T)])
    )
    assert h.shape == (1, len(T), 96) and not h.requires_grad
    assert not net.fuse._forward_hooks
    with pytest.raises(ValueError):
        encode(net.train(), None, None, None)
