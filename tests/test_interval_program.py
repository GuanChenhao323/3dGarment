import torch

from scripts.train_interval_program import (
    HIGH,
    LOW,
    E,
    K,
    Program,
    decode,
    endpoint_error,
    loss,
)


def test_boundary_separates_ease_and_gather():
    # Same maximum, distinct minimum. Flipping sides exchanges interval endpoints.
    t = torch.tensor([0, 1, 3, 4])
    p = torch.nn.functional.one_hot(torch.tensor([1, 3, 3, 3]), 5).double()
    e = torch.zeros(4, 2, E, dtype=torch.double)
    g = torch.zeros(4, 2, K, dtype=torch.double)
    e[:, :, -1] = 1
    g[:, :, 0] = 1
    v = endpoint_error(p, e, g, t, e[:, 0], g[:, 0])
    torch.testing.assert_close(v, p.new_tensor([LOW / 2, LOW / 2, 0.0, 2 * LOW]))
    g[:, :, 0] = 0
    g[:, :, -1] = 1
    w = endpoint_error(p, e, g, t, e[:, 0], g[:, 0])
    torch.testing.assert_close(
        w, p.new_tensor([LOW / 2, HIGH - LOW / 2, 0.0, 2 * HIGH])
    )


def test_side_order_and_gradients():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2)
        a = Program()
        x = torch.randn(5, 2, 392)
        out = a(x)
        y = torch.tensor([[0, 0], [1, 0.04], [2, 0.09], [3, 0.35], [4, 1.02]])
        rev = y.clone()
        rev[:, 0] = torch.tensor([0, 2, 1, 4, 3])
        for joint in (True, False):
            torch.testing.assert_close(
                loss(out, y, joint), loss(a(x.flip(1)), rev, joint)
            )
        loss(out, y, True).sum().backward()
        assert all(torch.isfinite(p.grad).all() for p in a.parameters())


def test_decode_roles():
    codes, _ = decode((torch.eye(5) * 10, torch.zeros(5, 2, E), torch.zeros(5, 2, K)))
    assert codes[0] == 0
    assert [c[:2] for c in codes[1:]] == [
        ["ease", 0],
        ["ease", 1],
        ["gather", 0],
        ["gather", 1],
    ]
    assert 0 < codes[1][2] == codes[2][2] < 0.1
    assert 1.1 < codes[3][2] == codes[4][2] < 3.0


def test_interval_loss_against_signed_cdf():
    # Directly enumerate both endpoints on the signed grid, including point mass at zero.
    grid = torch.cat(
        (
            torch.linspace(0, LOW, E, dtype=torch.double),
            torch.linspace(LOW, HIGH, K, dtype=torch.double)[1:],
        )
    )
    axis = torch.cat((-grid[1:].flip(0), grid))
    zero = grid.numel() - 1

    def distribution(p, e, g):
        a = torch.zeros(2, len(axis), dtype=torch.double)
        a[:, zero] = p[0]
        for side, sign in enumerate((1, -1)):
            a[side, zero] += p[side + 1]
            a[1 - side, zero + sign * torch.arange(E)] += p[side + 1] * e[side]
            a[:, zero + sign * (torch.arange(K) + E - 1)] += p[side + 3] * g[side]
        torch.testing.assert_close(a.sum(1), torch.ones(2, dtype=torch.double))
        return a.cumsum(1)[:, :-1]

    rng = torch.Generator().manual_seed(17)

    def rand(n):
        return torch.randn(n, dtype=torch.double, generator=rng).softmax(-1)

    p, e, g = rand((5, 5)), rand((5, 2, E)), rand((5, 2, K))
    t = torch.arange(5)
    a, b = rand((5, E)), rand((5, K))
    score = endpoint_error(p, e, g, t, a, b)
    for i in range(5):
        pred = distribution(p[i], e[i], g[i])
        truth = distribution(
            torch.eye(5, dtype=torch.double)[i], a[i].expand(2, E), b[i].expand(2, K)
        )
        torch.testing.assert_close(
            score[i], ((pred - truth).square() * axis.diff()).sum(1).mean()
        )
