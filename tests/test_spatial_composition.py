import pytest
import torch

from experiments.structure import spatial_composition as m


def test_legal_exchange():
    a = {("a",): (1, 0, 0), ("z",): (1, 0, 0), ("a", "z"): ((0, 0, 0),)}
    b = {
        **a,
        ("b",): (1, 1, 0),
        ("b", "b"): ((0, 1, 0),),
        ("y",): (1, 1, 0),
        ("y", "y"): ((0, 1, 0),),
    }
    lower = {k: k[0] in ("z", "y") for k in b}
    assert m.interface(a, lower) == (("z", 0),)
    peer, n = m.schedule([a, b], lower)
    assert peer.tolist() == [1, 0] and n == 1
    row = m.combine(a, b, lower)
    assert ("y",) in row and ("b",) not in row
    assert m.compile_actions(row)
    b["a", "z"] = ((0, 1, 0),)
    b["z",] = (0, 1, 0)
    peer, n = m.schedule([a, b], lower)
    assert peer.tolist() == [0, 1] and n == 2


def test_marginal_preservation_and_visual_boundary():
    peer = torch.tensor([1, 0, 2])
    y = torch.arange(12).reshape(3, 4)
    mask = torch.tensor([True, False, False, True])
    z = m.exchange(y, peer, mask)
    assert z[0].tolist() == [4, 1, 2, 7]
    assert torch.equal(m.exchange(z, peer, mask), y)
    x = torch.arange(3)[:, None].expand(-1, 4 * m.DIM + m.D)
    t = m.visual(x, peer)
    assert torch.equal(m.visual(t, peer), x)
    assert t[0, [0, 2 * m.DIM, -m.D, -m.D // 2]].tolist() == [0, 1, 0, 1]
    with pytest.raises(ValueError):
        m.exchange(y, torch.tensor([2, 0, 1]), mask)
