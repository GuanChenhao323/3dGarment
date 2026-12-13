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
