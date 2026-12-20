import torch
from train_cycle_messages import ARMS, Model, decode, encode, pack, targets


def test_transport_renumber_shift_reverse_operands_and_permute():
    data = (
        {"a": 6, "b": 4},
        [(("a", 2), ("b", 0), 0), (("a", 3), ("a", 5), 1), (("b", 1), ("a", 0), 0)],
    )

    def rename(a):
        p, i = a
        return p + "x", (i + 2) % data[0][p]

    other = (
        {"bx": 4, "ax": 6},
        [(rename(b), rename(a), f) for a, b, f in reversed(data[1])],
    )
    torch.manual_seed(1212)
    vis = torch.randn(1, 1440) / 38
    model = Model()
    for a in ARMS:
        p, q = model(vis, pack([encode(data)]), a)
        u, v = model(vis, pack([encode(other)]), a)
        torch.testing.assert_close(p, u.flip(0)[:, [0, 2, 1, 4, 3]])
        torch.testing.assert_close(q, v.flip(0)[:, [1, 0, 3, 2]])
        x, y = model(torch.cat((vis, vis)), pack([encode(data), encode(other)]), a)
        torch.testing.assert_close(x[:3], p)
        torch.testing.assert_close(y[3:], v)


def test_roles_and_log_amounts():
    seq = [0, ["ease", 0, 0.03], ["gather", 1, 1.4]]
    y = torch.tensor(targets(seq))
    assert y[:, 0].tolist() == [0, 1, 4]
    out = decode(torch.eye(5)[[0, 1, 4]], y[:, 1:2].expand(3, 4))
    assert out[0] == 0 and out[2][:2] == seq[2][:2]
    assert abs(out[1][2] - 0.03) < 1e-6 and abs(out[2][2] - 1.4) < 1e-6
    assert decode(torch.tensor([[0, 1, 1, 0, 0]]), torch.zeros(1, 4)) == [0]
