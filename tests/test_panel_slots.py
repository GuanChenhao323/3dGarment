import numpy as np
import pytest
from anonymous_pattern import context
from panel_slots import invert, layouts, match, targets


def sample():
    t = [8, 4, 5, 3, 9, 4, 9, 2]
    st = np.array([[x, *s[:3], 0] for x, s in zip(t, context(t), strict=True)])
    y = np.zeros((len(t), 2))
    y[0] = 3, 0.2
    y[2] = 2, 0.1
    return st, y


def test_direction():
    st, y = sample()
    sizes, _, slots, rules = targets(st, y)
    assert sizes == [3, 3]
    assert slots[:, 2].tolist() == [5, 1, 3, 2, 4, 0]
    assert slots[:, 3].tolist() == [1, -1, 0, 0, -1, 1]
    assert rules[:, 0].tolist() == [4, 0, 2, 1, 0, 3]
    assert np.allclose(rules[:, 1], [0.2, 0, 0.1, 0.1, 0, 0.2])
    assert np.array_equal(layouts(sizes)[:, [0, 1, 5]], slots[:, [0, 1, 5]])
    assert [invert(invert(i)) for i in range(5)] == list(range(5))
    assert not targets(st)[-1].any()


def test_global():
    scores = np.array([[0, 5, 4, 0], [5, 0, 0, 4], [4, 0, 0, 0], [0, 4, 0, 0]], float)
    assert match(scores) == [(0, 2), (1, 3)]
    np.fill_diagonal(scores, 6)
    assert match(scores) == []
    scores[0, 1] = np.nan
    with pytest.raises(ValueError):
        match(scores)


def test_binding_isolation():
    torch = pytest.importorskip("torch")
    from slot_net import SlotNet

    torch.set_num_threads(1)
    torch.manual_seed(3)
    net = SlotNet(4).eval()
    s, y = sample()
    n, _, slots, rules = targets(s, y)
    rings = torch.tensor([n])
    x = torch.rand(1, 4)
    edges = torch.from_numpy(slots)[None]
    valid = torch.ones(1, 6, dtype=torch.bool)
    ann = torch.from_numpy(rules)[None]
    args = (net.encoder(x), torch.tensor([2]), rings, edges, valid, True)
    a = net(*args)
    b = net(*args, edges[:, :, 2])
    assert torch.equal(a[1], b[1]) and torch.equal(a[-1], b[-1])
    assert not torch.equal(a[3], b[3])
    assert torch.allclose(a[1], a[1].transpose(1, 2))
    for labs in (ann, None):
        net.zero_grad(set_to_none=True)
        loss, terms = net.loss(x, rings, edges, valid, torch.zeros(1, 6, 14), labs)
        assert torch.isfinite(loss)
        loss.backward()
        if labs is None:
            assert not terms[-2:].any()
            assert net.rule.weight.grad is None
        else:
            assert net.rule.weight.grad.abs().sum() > 0
