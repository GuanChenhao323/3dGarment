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


def test_conflict_accounting():
    import numpy as np
    from audit_port_prices import analyze

    v = (1, 0, 0)
    keys = [("a",), ("b",), ("a", "b")]
    link = ((0, 0, 0),)
    dec = Decoder(keys, [[(), v], [(), v], [(), link, ((0, 0, 1),)]])
    z = np.array([0.0, 4.0, 0.0, 4.0, 2.0, 1.0, 0.0])
    final = {"actions": [1], "picks": [1, 1, 1], "regret": 1.0}
    target = dict(zip(keys, [v, v, link], strict=True))
    a = analyze(dec, z, final, target)
    assert (a["endpoints_missing"], a["restored"], a["pair_fixed"], a["same"]) == (
        2,
        1,
        1,
        1,
    )
    target[keys[-1]] = ((0, 0, 1),)
    a = analyze(dec, z, final, target)
    assert (a["harm"], a["available"], a["gap_micro"]) == (1, 1, 1000000)
    target[keys[-1]] = ((0, 0, 2),)
    a = analyze(dec, z, final, target)
    assert a["available"] == 0 and a["restored"] == 1


def test_conflicts_can_change_at_fixed_solution():
    from check_port_invariance import measure

    dec = Decoder(
        [("a",), ("b",), ("a", "b")],
        [[(), (1, 0, 0)], [(), (1, 0, 0)], [(), ((0, 0, 0),)]],
    )
    z = torch.tensor([[0.0, 3.0, 0.0, 3.0, 0.2, 0.0]], dtype=torch.double)
    result = measure(dec, z, [[1, 1, 1]])[0]
    assert result["0"]["hard"] == 2 and result["20"]["hard"] == 0
    assert result["0"]["gap_micro"] == 200000 and result["20"]["gap_micro"] == 0
