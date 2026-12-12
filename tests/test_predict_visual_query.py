import pytest

torch = pytest.importorskip("torch")
from anonymous_pattern import FREE, OPEN
from predict_visual_query import propose
from train_serial_plain import Plain
from train_visual_query import QueryHead


def test_hook_scoped(monkeypatch):
    net = Plain(1440).eval()
    x = torch.zeros(3, 1440)
    h = torch.randn(3, 96)

    def call(img, mask):
        net.next_event(h)
        return net.next_event(h + 1)

    monkeypatch.setattr(net, "propose", call)
    b = call(x, True)
    m = QueryHead("pooled")
    assert torch.equal(propose(net, x, m), b)
    with torch.no_grad():
        m.readout[-1].bias[OPEN] = 1
    z = propose(net, x, m)
    assert torch.allclose(z[:, OPEN], b[:, OPEN] + 1)
    assert torch.equal(z[:, FREE], b[:, FREE])
    assert torch.equal(call(x, True), b)
