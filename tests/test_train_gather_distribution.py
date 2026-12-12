import numpy as np
import pytest

torch = pytest.importorskip("torch")
import train_gather_distribution as d


def test_interpolate_and_order():
    x = torch.arange(6 * 96).reshape(3, 2, 96)
    y = torch.tensor([[0.0, 0.0], [3.0, d.LOW], [4.0, d.HIGH]])
    z, t = d.ordered(x, y)
    assert torch.equal(z[0], x[1].flatten()) and torch.equal(
        z[1], x[2].flip(0).flatten()
    )
    assert t.argmax(1).tolist() == [0, 128]
    vals = torch.linspace(d.LOW, d.HIGH, 112)
    w = d.targets(vals)
    assert torch.allclose(w.sum(1), torch.ones(len(w)))
    assert np.allclose(w.numpy() @ np.log(d.grid()), vals.numpy(), atol=1e-6)
    assert d.ordered(x[:1], y[:1])[0].shape == (0, 192)
    with pytest.raises(ValueError):
        d.targets(torch.tensor([1.7]))


def test_scheduled_training():
    offsets = np.arange(8)
    order = d.hashlib.sha256(
        np.concatenate(d.batches(offsets, 0)).tobytes()
    ).hexdigest()
    samples = [(torch.zeros(1, 192), d.targets(torch.tensor([0.15])))] * 7
    net, h = d.train(samples, offsets, [order])
    assert (
        h[0]["n"] == 7
        and h[0]["steps"] == 1
        and net(torch.zeros(1, 192)).shape == (1, 129)
    )
    with pytest.raises(ValueError):
        d.train(samples, offsets, ["changed"])
