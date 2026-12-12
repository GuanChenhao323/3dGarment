import numpy as np
import pytest

torch = pytest.importorskip("torch")
from anonymous_model import Anonymous
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN, context
from repair_training import VertexHead
from train_repair_head import extract, frozen, pack


def test_packed_features():
    actions = [
        [OPEN, FREE, FREE, NEXT, CLOSE, FREE, FREE, END],
        [OPEN, FREE, FREE, CLOSE, END],
    ]
    steps = np.asarray(
        [[t, *s[:3], 0] for a in actions for t, s in zip(a, context(a), strict=True)],
        np.int16,
    )
    shapes = steps, np.zeros((len(steps), 14), np.float32), np.array([0, 8, 13])
    y = torch.zeros(len(steps), 2)
    y[8, 0] = 3
    net = Anonymous(48).eval()
    x = torch.randn(2, 48)
    records = extract(net, x, shapes, (y, y + 1))
    h, g, v, _p, _k, _t, a, b = pack(records, [1, 0])
    assert g[:, 2].tolist() == [3, 1, 2, 0, 7, 5, 6, 4, 8, 9]
    assert a[0, 0] == 3 and torch.equal(b, a + 1)
    assert not h.requires_grad
    head = VertexHead()
    torch.nn.init.normal_(head.vertex[-1].weight)
    independent = torch.cat([head(*records[j][:3]) for j in (1, 0)])
    torch.testing.assert_close(head(h, g, v), independent, atol=1e-5, rtol=1e-5)
    assert torch.equal(pack(records, [1, 0])[1], g)
    assert not net.drawing[-1]._forward_pre_hooks
    with pytest.raises(ValueError):
        frozen(net.train(), None, None, None)
