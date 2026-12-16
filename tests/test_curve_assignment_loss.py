import itertools

import numpy as np
import pytest
import torch
from curve_assignment_loss import (
    INTERVALS,
    auxiliary,
    best,
    chamfer,
    choices,
    costs,
    profile,
    sample,
    structure,
)
from train_panel_vectors import topology

from sewable.eval.metrics import polygon_centroid, resample_closed
from sewable.gen.schema import _decode_edge


@pytest.mark.parametrize(
    "code,c",
    [
        (0, [0, 0, 0, 0]),
        (1, [5, 22, 0, 0]),
        (2, [3, -9, -3, 14]),
        (3, [12, 0, 0, 0]),
        (3, [-13, 0, 0, 0]),
        (3, [80, 0, 0, 0]),
        (3, [-75, 0, 0, 0]),
    ],
)
def test_curve_samples(code, c):
    xy = torch.tensor([[9.0, 11.0], [67.0, 34.0]], dtype=torch.float64)
    z = profile(
        xy,
        torch.tensor([1, 0]),
        torch.tensor([code, code]),
        torch.tensor([c, c]).double(),
    )[0]
    op = [["line"], ["quad", c[:2]], ["cubic", c[:2], c[2:]], ["arc", c[0]]][code]
    e = _decode_edge(op, *xy.numpy())
    np.testing.assert_allclose(
        z.numpy(),
        np.stack([e.point(i / INTERVALS) for i in range(INTERVALS)]),
        atol=1e-8,
    )


def test_sampling_and_backpropagation():
    xy = torch.tensor(
        [[0.0, 0.0], [42.0, -7.0], [46.0, 32.0], [-2.0, 23.0]],
        dtype=torch.double,
        requires_grad=True,
    )
    top = topology([4], torch.empty(0, 2, dtype=torch.long), 4)
    kind = torch.arange(4)
    ctl = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0],
            [3.0, 2.0, 0.0, 0.0],
            [4.0, -12.0, 2.0, 8.0],
            [4.0, 0.0, 0.0, 0.0],
        ],
        dtype=xy.dtype,
    )

    def f(x):
        return sample(x, top, kind, ctl)

    poly = profile(xy.detach(), top[1], kind, ctl).flatten(0, 1).numpy()
    expected = resample_closed(poly - polygon_centroid(poly), min_n=64, max_n=64)
    np.testing.assert_allclose(f(xy).detach().numpy()[0], expected, atol=1e-8)
    torch.testing.assert_close(f(xy + 200), f(xy))
    assert torch.autograd.gradcheck(f, (xy,), fast_mode=True)


def test_exact_assignment():
    key = structure(
        [3, 3, 3, 3], torch.tensor([[0, 1], [1, 2], [3, 4], [4, 5], [6, 7], [9, 10]])
    )
    assert key == (4, ((0, 0), (1, 1), (2, 3)))
    plan = choices(key)
    rng = np.random.default_rng(1212)
    for _ in range(15):
        c = rng.random((4, 4))
        p = best(c, plan)
        valid = [u for u in itertools.permutations(range(4)) if set(u[:2]) == {0, 1}]
        assert tuple(p) in valid
        assert sum(c[i, p[i]] for i in range(4)) == pytest.approx(
            min(sum(c[i, j] for i, j in enumerate(u)) for u in valid)
        )


def test_legal_exchange_and_active_gradient():
    x = torch.tensor(
        [[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]], dtype=torch.double
    )
    y = torch.stack([x, x * 2, x * 4])
    plan = choices((3, ((0, 1), (1, 2))))
    assert auxiliary(y[[2, 1, 0]], y, [plan])[1].item() == 0
    pred = y[[1, 0, 2]].clone().requires_grad_(True)
    diag, gap, active = auxiliary(pred, y, [plan])
    assert active == 1 and gap > 0 and diag >= gap
    d = costs(pred.detach().numpy(), y.numpy())
    np.testing.assert_allclose(d.diagonal(), chamfer(pred, y).detach().numpy())
    # Locally check the selected branches away from nearest-point ties.
    pred = (pred.detach() + torch.tensor([0.062, 0.114])).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda z: auxiliary(z, y, [plan])[1], (pred,), fast_mode=True
    )
    gap = auxiliary(pred, y, [plan])[1]
    gap.backward()
    assert torch.isfinite(pred.grad).all() and pred.grad.norm() > 0


def test_assignment_gap_when_large_distances_almost_cancel():
    rng = np.random.default_rng(1212)
    y = torch.from_numpy(rng.normal(size=(3, 64, 2)).astype("float32")) * 100
    x = y[[1, 0, 2]].clone()
    x[0, :, 1] += 1e5
    x.requires_grad_(True)
    plan = choices((3, ((0, 1), (1, 2))))
    _, z, active = auxiliary(x, y, [plan])
    assert active == 1
    assert 3 * z.item() == pytest.approx(39.50248556353818, abs=1e-5)
    z.backward()
    assert torch.isfinite(x.grad).all()
