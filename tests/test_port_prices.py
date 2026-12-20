import pytest
import torch
from train_port_prices import Decoder, Incidence, cost, pool


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("marginal", [False, True])
def test_transfer(batch, marginal):
    decoder = Decoder(
        [("a",), ("b",), ("a", "b"), ("a", "a")],
        [
            [(), (1, 1, 1), (0, 1, 1)],
            [(), (1, 0, 0)],
            [(), ((0, 0, 0),)],
            [(), ((1, 2, 1),)],
        ],
    )
    # Two operation alternatives on the same cross-panel stitch.
    group = torch.tensor([0, 0, 0, 1, 1, 2, 2, 2, 3, 3])
    parent = torch.tensor([0, 1, 2, 3, 4, 5, 6, 6, 7, 8])
    target = torch.tensor([[1, 4, 6, 9], [2, 3, 5, 9], [1, 4, 7, 9]])
    inc = Incidence(decoder)
    torch.manual_seed(1212)
    z = torch.randn((3, len(parent)), dtype=torch.double, requires_grad=True)
    t = parent[target] if marginal else target
    shifted, p, q, price = inc.transfer(z, group, parent, batch)
    d = inc.degree[:, None]
    upper = (p * torch.expm1(-price * d) + q * torch.expm1(price * d)).sum(1)
    assert (upper <= 1e-12).all()
    bound = ((p * torch.expm1(-price * d) + q * torch.expm1(price * d)) / d).sum(0)
    delta = cost(shifted, group, parent, t, marginal) - cost(
        z, group, parent, t, marginal
    )
    assert ((delta.mean() if batch else delta) <= bound + 1e-10).all()
    for y in target:
        torch.testing.assert_close(z[:, y].sum(1), shifted[:, y].sum(1))
        torch.testing.assert_close(
            pool(z, parent, 9)[:, parent[y]].sum(1),
            pool(shifted, parent, 9)[:, parent[y]].sum(1),
        )

    def loss(v):
        s = inc.transfer(v, group, parent, batch)[0]
        return cost(s, group, parent, t, marginal).mean()

    assert torch.autograd.gradcheck(loss, (z,))
