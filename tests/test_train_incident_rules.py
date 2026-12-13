import pytest
import torch
from train_incident_rules import Incident, decode, endpoints, graphs, loss, pack

I = torch.tensor([[0, 1], [4, 5], [1, 2], [5, 6], [3, 0], [9, 10]])


def test_neighbors():
    g = graphs(I)
    assert (g[:, 0] == -1).all()
    assert g[:, 1].tolist() == [[4, 2], [-1, 3], [0, -1], [1, -1], [-1, 0], [-1, -1]]
    assert sorted((g[:, 1] >= 0).sum(1).tolist()) == sorted(
        (g[:, 2] >= 0).sum(1).tolist()
    )
    with pytest.raises(ValueError):
        graphs(I[[0, 0]])


def test_pack_and_side_swap():
    m = Incident()
    x = endpoints(torch.randn(11, 98), I)
    y = torch.tensor([[0.0, 0.0], [3.0, 0.1], [4.0, 0.3]])
    g = graphs(I)
    a, b, c = pack([(x, g, y)] * 2)
    assert c.shape == (6, 2)
    cls, amount = m(x, g[:, 1])
    for u, v in zip((cls, amount), m(a, b[:, 1]), strict=True):
        torch.testing.assert_close(u.repeat(2, 1), v)
    p = torch.arange(6) ^ 1
    rev = graphs(I[p])
    r, t = m(x.flip(1), rev[:, 1])
    torch.testing.assert_close(r, cls[:, [0, 2, 1]])
    torch.testing.assert_close(t, amount.flip(1))
    loss((cls, amount), y).backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters())


def test_decode():
    pred = decode((torch.eye(3), torch.tensor([[1.0, 1.0], [0.0, 1.0], [1.0, 0.0]])))
    assert pred == [0, ["gather", 0, 1.1], ["gather", 1, 1.1]]
