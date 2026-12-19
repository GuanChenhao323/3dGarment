import math

import pytest
import torch
from train_material_choice import AXIS, Material, N, decide, label, loss, rules


def test_swap_and_gradient():
    torch.manual_seed(4)
    net = Material()
    x = torch.randn(4, 2, 196)
    y = net(x)
    swapped = net(x.flip(1))
    assert torch.equal(y[:, 0], swapped[:, 0])
    assert torch.equal(y[:, 1 : N + 1], swapped[:, N + 1 :])
    tags = label(
        torch.tensor([[0, 0], [2, 0.03], [3, math.log(1.1)], [4, math.log(10.0)]])
    )
    lo, hi, w = tags.double().T
    assert (lo + w * (hi - lo)).tolist() == pytest.approx([0, 0, N, N + 1], abs=1e-5)
    loss(y, tags).backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters())
    with pytest.raises(ValueError):
        label(torch.tensor([[3, math.log(11.0)]]))


def test_soft_target():
    u = float(0.4 * AXIS[31] + 0.6 * AXIS[32])
    tags = label(torch.tensor([[4, -math.log(u)]]))
    assert tags[0, :2].tolist() == [N + 32, N + 33]
    assert tags[0, 2].item() == pytest.approx(0.6, abs=1e-5)


def test_decisions_exhaustive():
    torch.manual_seed(14)
    p = torch.rand(5, 2 * N + 1, dtype=torch.double)
    p = p / p.sum(1, keepdim=True)
    sizes = torch.tensor([[130, 140], [1, 1], [12, 30], [89, 126], [410, 120]])
    pick, median, value = decide(p, sizes)
    choices = rules(torch.arange(2 * N + 1))
    for j, (a, b) in enumerate(sizes.tolist()):

        def cost(item, a=a, b=b, j=j):
            i, candidate = item
            x, y = 1.0, 1.0
            if candidate:
                if candidate[1]:
                    y = candidate[2]
                else:
                    x = candidate[2]
            k = (x * a + y * b) / (x * x + y * y)
            x, y = x * k, y * k
            cover = 0
            for z, w in zip(choices, p[j].tolist(), strict=True):
                err = (
                    abs(x - y)
                    if not z
                    else abs(y / z[2] - x)
                    if z[1]
                    else abs(x / z[2] - y)
                )
                cover += w * (err <= 3)
            return -round(cover, 12), (x - a) ** 2 + (y - b) ** 2, i

        best = min(map(cost, enumerate(choices)))
        assert pick[j].item() == best[2]
        assert value[j].item() == pytest.approx(-best[0])
        assert (
            value[j].item() + 1e-10 >= -cost((median[j].item(), choices[median[j]]))[0]
        )


def test_no_mass_and_side():
    p = torch.zeros(3, 2 * N + 1)
    p[0, 0] = p[1, 1] = p[2, N + 1] = 1
    sizes = torch.tensor([[100, 100], [1000, 100], [100, 1000]])
    a, b, v = decide(p, sizes)
    assert a.tolist() == b.tolist() == [0, 1, N + 1]
    assert v.tolist() == [1.0, 1.0, 1.0]
    with pytest.raises(ValueError):
        decide(p * 0, sizes)
