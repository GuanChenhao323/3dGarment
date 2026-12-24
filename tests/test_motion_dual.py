import math

import pytest
import torch

from experiments.structure import motion_dual as m


def data(joint=True):
    x = torch.tensor(
        [0.0, 140.0, 280.0, 0.0, 100.0, 0.0, 100.0, 140.0], dtype=torch.float64
    )
    xy = torch.stack([x, torch.zeros_like(x)], 1)
    idx = torch.tensor([[0, 1], [3, 4], [1 if joint else 7, 2], [5, 6]])
    length = torch.tensor(
        [[140.0, 100.0], [140.0, 100.0]], dtype=x.dtype, requires_grad=True
    )
    labels = torch.zeros_like(length)
    return xy, idx, length, labels


def test_cancellation_is_not_independent():
    args = data()
    z, activity = m.losses(*args, [(8, 2)])
    assert z["independent"] == 0 and z["shared"] > 0
    assert int(activity[0]) == 1
    z["shared"].backward()
    assert (args[2].grad[:, 0] > 0).all() and (args[2].grad[:, 1] < 0).all()
    z, _ = m.losses(*data(False), [(8, 2)])
    assert z["independent"] == z["shared"] == 0


def test_dual_is_lower_bound_for_sampled_box_motions():
    args = data()
    b, a, idx, _ = m.system(*args)
    _, cert, _, _ = m.candidates(
        b, a, idx, torch.zeros(4, dtype=torch.long), torch.zeros(8, dtype=torch.long), 1
    )
    gen = torch.Generator().manual_seed(1212)
    u = torch.rand((512, 8, 2), generator=gen, dtype=a.dtype) * 20 - 10
    error = (b + (u[:, idx] * a).sum((-2, -1))).relu()
    w = error.clamp_max(12)
    assert (
        cert.item() > 0 and (w * (error - 0.5 * w)).sum(1).min() >= cert.item() - 1e-8
    )


@pytest.mark.parametrize(
    ("code", "ratio", "expected"),
    [
        (0, 1.0, (37.0, -43.0)),
        (1, 1.4, (-3.0, -43.0)),
        (2, 1.25, (-63.0, 37.0)),
        (3, 1.4, (-3.0, -3.0)),
        (4, 1.25, (-63.0, 57.0)),
    ],
)
def test_sides_and_interval(code, ratio, expected):
    xy, idx, length, label = data()
    label[0] = label.new_tensor([code, math.log(ratio)])
    b, _, _, _ = m.system(xy, idx, length, label)
    assert b[:2].tolist() == pytest.approx(expected)


def test_degenerate_and_cross_design():
    xy, idx, length, label = data()
    xy[0] = xy[1]
    _, a, _, keep = m.system(xy, idx, length, label)
    assert keep.tolist() == [False, True] and a[:2].abs().sum() == 0
    with pytest.raises(ValueError):
        m.losses(xy, idx, length, label, [(3, 1), (5, 1)])
