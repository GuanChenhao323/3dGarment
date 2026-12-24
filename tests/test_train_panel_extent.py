import torch

from experiments.structure.train_panel_extent import (
    batch,
    choose,
    conflicts,
    penalties,
    supports,
)


def test_conflicts_against_permutation_with_loops_and_parallel_stitches():
    rng = torch.Generator().manual_seed(302)
    for n in (1, 2, 4, 8):
        for _ in range(12):
            x = torch.randint(3, (n, n), generator=rng)
            a = x + x.T
            got = conflicts(a)
            for i in range(n):
                for j in range(n):
                    order = list(range(n))
                    order[i], order[j] = j, i
                    assert bool(got[i, j]) != (torch.equal(a, a[order][:, order]))


def test_translation_and_finite_gradient():
    x = torch.tensor(
        [[0.0, 0.0], [4.0, 0.0], [4.0, 6.0], [0.0, 6.0]], requires_grad=True
    )
    p = torch.zeros(4, dtype=torch.long)
    a = supports(x, p, 1)
    b = supports(x.roll(1, 0) + torch.tensor([50.0, -44.0]), p, 1)
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(a[0, [0, 4, 8, 12]], torch.tensor([2.0, 3.0, 2.0, 3.0]))
    a.sum().backward()
    assert torch.isfinite(x.grad).all() and x.grad.norm() > 0


def test_nearest_nonexchangeable_with_ties_and_exact_duplicate():
    a = torch.diag(torch.arange(4))
    h = torch.tensor([[0.0], [0.0], [5.0], [-5.0]])
    pairs, s = choose(h, a)
    assert pairs.tolist() == [[0, 2], [1, 2], [2, 0], [3, 0]]
    assert (s == 20).all()
    z = batch([(h, pairs, s), (h, pairs, s)])
    assert torch.equal(z[1][4:], pairs + 4)
    assert not len(choose(h, torch.zeros_like(a))[0])


def test_relative_penalty_cancels_common_error():
    x = torch.tensor([[2.0], [2.0]], requires_grad=True)
    t = torch.zeros_like(x)
    p = torch.tensor([[0, 1]])
    s = torch.tensor([20.0])
    shared = penalties(x, t, p, s)
    assert shared["solo"] > 0 and shared["relative"] == 0
    opp = penalties(x * torch.tensor([[1.0], [-1.0]]), t, p, s)
    torch.testing.assert_close(opp["solo"], opp["relative"])
    empty = penalties(x, t, p[:0], s[:0])
    empty["relative"].backward()
    assert not x.grad.any()
