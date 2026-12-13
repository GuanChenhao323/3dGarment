import torch
from train_gather_contrast import HIGH, LOW, Amount, objective, pairings


def test_cycles_preserve_support():
    g = [[0], [1, 3], [2, 5, 4]]
    for epoch in range(3):
        p = pairings(g, 6, epoch, False)
        q = pairings(g, 6, epoch, True)
        assert p[0] == q[0] == 0
        for a in (p, q):
            assert a.sort().values.tolist() == list(range(6))
            assert (a != torch.arange(6)).sum() == 5
        assert p[1] == 3 and p[3] == 1 and sorted(p[g[2]].tolist()) == [2, 4, 5]


def test_singleton_and_translation():
    e = torch.tensor([0.1, -0.1], requires_grad=True)
    f = e.clone()
    inactive = torch.zeros_like(e, dtype=torch.bool)
    a = objective(e, f, inactive, False)
    assert a == objective(e, f, inactive, True)
    assert torch.isclose(a / 2, objective(e, f, ~inactive, True))
    assert objective(e, -f, ~inactive, True) > a
    a.backward()
    assert torch.isfinite(e.grad).all()


def test_both_directions():
    x = torch.randn(3, 2, 392)
    net = Amount()
    y = net(x)
    torch.testing.assert_close(y.flip(1), net(x.flip(1)))
    assert (y >= LOW).all() and (y <= HIGH).all()
