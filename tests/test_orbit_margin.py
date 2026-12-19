import itertools

import numpy as np
import pytest
import torch
from curve_assignment_loss import best, choices, costs
from orbit_margin import margins, penalty


def test_orbit_and_clones():
    plan = choices((4, ((0, 1), (1, 2), (2, 3))))
    pts = np.array([0.0, 0.0, 8.0, 22.0])
    mats = margins(abs(pts[:, None] - pts[None, :]), plan)
    assert mats["flat"][0].tolist() == [0.0, 3.0, 3.0, 0.0]
    assert mats["adaptive"][0].tolist() == [0.0, 0.0, 2.0, 0.0]
    assert mats["adaptive"][3].tolist() == [0.0, 0.0, 2.0, 0.0]
    assert mats["adaptive"][2, 3] == 3.0
    with pytest.raises(ValueError):
        margins(np.eye(4) * np.nan, plan)


def test_identical_roles():
    plan = choices((4, ((0, 1), (0, 2), (0, 3))))
    pts = np.array([0.0, 4.0, 8.0, 22.0])
    mat = margins(abs(pts[:, None] - pts[None, :]), plan)["adaptive"]
    assert not mat[1:, 1:].any()
    assert mat[3, 0] == 1.0


@pytest.mark.parametrize("exact", [True, False])
def test_gradient_and_brute_force(exact):
    plan = choices((4, ((0, 1), (1, 2), (2, 3))))
    rng = np.random.default_rng(470)
    y = rng.normal(size=(4, 12, 2)) * 10
    x = y[::-1].copy() if exact else y[[0, 2, 1, 3]] + rng.normal(size=y.shape)
    c = costs(x, y)
    good = best(c, plan)
    xt = torch.tensor(x, requires_grad=True)
    yt = torch.tensor(y)
    m = margins(costs(y, y), plan)["adaptive"]

    def f(t):
        z = costs(t, y)

        def total(cost, p):
            return cost[np.arange(4), list(p)].sum()

        return (
            min(total(z, p) for p in ((0, 1, 2, 3), (3, 2, 1, 0)))
            - min(total(z - m, p) for p in itertools.permutations(range(4)))
        ) / 4

    value, _ = penalty(xt, yt, c, good, m)
    assert value.item() == pytest.approx(f(x))
    value.backward()
    if exact:
        assert value.item() == 0 and not xt.grad.count_nonzero()
    else:
        assert value.item() > 0
        direction = rng.normal(size=x.shape)
        slope = (f(x + 1e-6 * direction) - f(x - 1e-6 * direction)) / 2e-6
        assert (xt.grad.numpy() * direction).sum() == pytest.approx(slope, abs=1e-7)


@pytest.mark.parametrize("mode", ["graph", "adaptive", "flat"])
def test_batch_matches_individual(mode):
    from train_orbit_margin import terms

    rng = np.random.default_rng(27)
    y = torch.tensor(rng.normal(size=(8, 13, 2)) * 8)
    x = (
        y[[1, 2, 0, 3, 4, 7, 6, 5]] + torch.tensor(rng.normal(size=y.shape))
    ).requires_grad_()
    plans = [
        choices((4, ((0, 1), (1, 2), (2, 3)))),
        choices((4, ((0, 1), (0, 2), (0, 3)))),
    ]
    parts = []
    mats = []
    for a, b, p in zip(x.chunk(2), y.chunk(2), plans, strict=True):
        c = costs(a.detach().numpy(), b.numpy())
        mats.append(margins(costs(b.numpy(), b.numpy()), p)[mode])
        parts.append(penalty(a, b, c, best(c, p), mats[-1])[0])
    _, batch, count = terms(x, y, plans, mats)
    avg = sum(parts) / 2
    assert count == sum(t.item() > 0 for t in parts)
    torch.testing.assert_close(batch, avg)
    torch.testing.assert_close(
        torch.autograd.grad(batch, x)[0], torch.autograd.grad(avg, x)[0]
    )
