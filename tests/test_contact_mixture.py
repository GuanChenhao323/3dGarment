import numpy as np
import torch

from experiments.structure import contact_mixture as m


def test_log_interval_in_extreme_tails():
    a = torch.tensor([0.0, 1.0, 1e4, -1e4], dtype=torch.float64, requires_grad=True)
    z = m.mass(a, torch.ones_like(a), torch.zeros_like(a), torch.ones_like(a) * 0.01)
    ref = torch.sigmoid(0.01 - a[:2]) - torch.sigmoid(-0.01 - a[:2])
    assert torch.allclose(z[:2].exp(), ref)
    assert torch.isfinite(z).all() and z[-1] == z[-2]
    z.sum().backward()
    assert torch.isfinite(a.grad).all()


def test_common_component_prevents_mixing_modes():
    g = torch.tensor([0, 0])
    w = torch.tensor([[0.55, 0.45]]).log()
    mu = torch.tensor([[1.3, 2.5], [1.5, 2.1]])
    scale = torch.tensor([[0.001, 0.4], [0.2, 0.001]])
    L = torch.tensor([100.0, 100.0]).log()
    args = w, mu, scale, L, torch.zeros(2), g
    assert m.choose(*args, False).tolist() == [mu[0, 0].item(), mu[1, 1].item()]
    joint = m.choose(*args, True)
    assert any(torch.equal(joint, v) for v in mu.T)
    ll = torch.tensor([[0.8, 0.2], [0.2, 0.8]])
    assert np.isclose(m.objective(w, ll.log(), g, True), -np.log(0.16) / 2)
    assert m.objective(w, ll.log(), g, False) < m.objective(w, ll.log(), g, True)


def test_anonymous_equivariant_and_no_amount_inputs():
    torch.manual_seed(42)
    readers = {k: (m.Predictor(), torch.zeros(100), torch.ones(100)) for k in m.ARMS}
    img = torch.randn(256)
    data = (
        {"a": 4, "b": 5},
        [(("a", 0), ("b", 3), 0), (("a", 2), ("b", 0), 1), (("a", 3), ("b", 2), 1)],
    )
    ops = [["ease", 1, 0.06], ["gather", 0, 1.95], ["gather", 1, 1.1]]
    diff = (
        {"x": 5, "z": 4},
        [(("x", 3), ("z", 0), 1), (("x", 1), ("z", 3), 1), (("x", 4), ("z", 1), 0)],
    )
    reverse = [["gather", 0, 1.1], ["gather", 1, 2.7], ["ease", 0, 0.22]]
    a = m.predict(data, ops, readers, img, -img)
    b = m.predict(diff, reverse, readers, img, -img)
    for k in a:
        assert np.allclose([r[2] for r in a[k]], [r[2] for r in reversed(b[k])])
        assert a[k][2] == ops[2]
        assert [r[:2] for r in a[k]] == [r[:2] for r in ops]
