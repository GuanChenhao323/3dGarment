import torch
from train_relative_outlines import auxiliary, neighbors, supports


def test_centre_and_gradient():
    x = torch.tensor(
        [[0.0, 0.0], [8.0, 1.0], [3.0, 4.0], [12.0, 3.0], [4.0, 5.0], [8.0, 9.0]],
        dtype=torch.double,
        requires_grad=True,
    )
    p = torch.tensor([0, 0, 0, 1, 1, 1])
    shift = torch.tensor([[11.0, 26.0], [-1.0, 24.0]])
    f = supports(x, p, 2)
    torch.testing.assert_close(f, supports(x + shift[p], p, 2))
    assert f[:, 0].tolist() == [4.0, 4.0]
    g = torch.autograd.grad(f.sum(), x)[0]
    assert torch.isfinite(g).all()
    torch.testing.assert_close(g[:3].sum(0), torch.zeros(2, dtype=g.dtype))


def test_do_not_cross_designs():
    t = torch.tensor([[0.0], [0.0], [8.0], [3.0], [8.0], [1.0]])
    i, j = neighbors(t, [3, 2, 1])
    assert i.tolist() == [0, 1, 2, 3, 4] and j.tolist() == [2, 2, 0, 4, 3]


def test_only_difference_penalty_cancels_shared_error():
    e = torch.full((2, 16), 5.0)
    pairs = (torch.tensor([0]), torch.tensor([1]))
    assert auxiliary(e, pairs, "relative") == 0
    assert auxiliary(e, pairs, "individual") > 0
    e[1] *= -1
    assert auxiliary(e, pairs, "relative") > auxiliary(e, pairs, "individual")
