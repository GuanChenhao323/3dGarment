import torch

from experiments.structure import fit_paired_roles as fit


def test_pairing_only_on_changed_roles():
    peers, n = fit.peer_sets([1, 2, 2, 2], ["a", "a", "b", "a"])
    assert peers == [[], [2], [1, 3], [2]] and n == 2
    selected, index, owner = fit.batch(
        torch.tensor([2, 0]), torch.tensor([0, 2, 3, 2]), torch.tensor([0, 2, 5, 8, 11])
    )
    assert selected.tolist() == [2, 0, 3, 0]
    assert index.tolist() == [5, 6, 7, 0, 1, 8, 9, 10, 0, 1]
    assert owner.tolist() == [0, 0, 0, 1, 1]


def test_swap_removes_layout_preference():
    y = torch.tensor([0, 1, 2, 2, 1, 2])
    ids = torch.tensor([0, 0, 1])
    x = torch.zeros(6, 3)
    x[0, 0] = 2
    x[3, 2] = 1
    _, p, n = fit.batch_loss(x, y, ids, 2)
    bias = torch.tensor([[8.0, 1.0, -1.0], [1.0, 0.0, 0.0], [3.0, 4.0, 5.0]]).repeat(
        2, 1
    )
    _, q, m = fit.batch_loss(x + bias, y, ids, 2)
    assert n == m == 1
    assert p[0] == 0 and p[2] == q[2] and p[1] != q[1]
    torch.testing.assert_close(
        p[2], torch.nn.functional.softplus(torch.tensor(-1.5)) / 2
    )
    assert fit.batch_loss(x.flip(0), y, ids, 2)[1][2] > p[2]


def test_donor_equivariance():
    head = fit.Correction()
    h, x, z = torch.randn(4, 2, 64), torch.randn(2, 1440), torch.randn(4, 3)
    idx = torch.tensor([0, 0, 1, 1])
    assert torch.equal(head(h, z, x, idx), z)
    with torch.no_grad():
        head.change[-1].weight.normal_()
    swapped = head(h.flip(1), z[:, [0, 2, 1]], x, idx)
    torch.testing.assert_close(head(h, z, x, idx), swapped[:, [0, 2, 1]])
