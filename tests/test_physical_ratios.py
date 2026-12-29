import torch

from experiments.structure import physical_ratios as q


def test_mass_matches_direct_cdf_and_is_monotone():
    torch.manual_seed(42)
    logp = torch.randn(4, 32, dtype=torch.double).log_softmax(1)
    off = torch.rand(4, 31, dtype=torch.double)
    logy = torch.tensor([1.1, 1.5, 2.0, 3.0], dtype=torch.double).log()
    length = torch.tensor([45.0, 150.0, 300.0, 600.0], dtype=torch.double)
    loc = q.locations(off)
    lo, hi = [
        ((logy + torch.log1p(sign * 3 / length))[:, None] - loc) / q.SCALE
        for sign in (-1, 1)
    ]
    atom = torch.expm1(q.MIN - logy).abs() * length <= 3
    expected = (
        logp.exp() * torch.cat((atom[:, None], hi.sigmoid() - lo.sigmoid()), 1)
    ).sum(1)
    mass = q.mass(logp, off, logy, length)
    torch.testing.assert_close(mass.exp(), expected)
    assert (mass >= q.mass(logp, off, logy, 2 * length)).all()


def test_extreme_targets_and_shared_reference_length():
    z = torch.zeros(4, 32, requires_grad=True)
    off = torch.full((4, 31), 0.2, requires_grad=True)
    targets = torch.tensor(
        [
            [0, 0, q.MIN, 150],
            [1, 1, q.MIN + 0.002, 150],
            [0, 27, 0.96, 150],
            [1, 31, 1.09861, 150],
        ]
    )
    for arm in q.ARMS:
        v = q.loss(z.log_softmax(1), off, targets, arm)
        v.backward()
        assert torch.isfinite(z.grad).all() and torch.isfinite(off.grad).all()
    torch.testing.assert_close(
        q.loss(z.log_softmax(1), off, targets, "fixed"),
        q.loss(z.log_softmax(1), off, targets, "physical"),
    )
    assert (
        q.mass(
            z.log_softmax(1), off, targets[:, 2], torch.tensor([0.0, 1.0, 3.0, 5000.0])
        )
        .isfinite()
        .all()
    )
