import torch

from experiments.structure.train_sewn_spacing import base, pair_indices, penalties


def test_panel_membership_and_shared_corner():
    idx = torch.tensor([[0, 1], [1, 2], [3, 0], [5, 6], [6, 7], [7, 4]])
    pairs = pair_indices(base.topology([4, 4], idx, 8))
    assert len(pairs) == 6
    assert {tuple(r) for r in pairs[:, :, 0].tolist()} == {
        (0, 1),
        (0, 3),
        (1, 3),
        (5, 6),
        (5, 7),
        (6, 7),
    }
    z = torch.arange(16, dtype=torch.float32).reshape(8, 2)
    v = penalties(z, (z / 120).asinh(), pairs)
    assert all(float(t) < 1e-10 for t in v.values())


def test_parallel_shift_is_invisible_to_chords():
    pairs = torch.tensor([[[0, 1], [2, 3]]])
    x = torch.tensor([[0.0, 0.0], [10.0, 0.0], [10.0, 40.0], [0.0, 40.0]])
    q = x.clone()
    q[:2] += torch.tensor([0.0, 10.0])
    v = penalties(q.requires_grad_(), (x / 120).asinh(), pairs)
    assert v["chord"] < 1e-10 and v["spacing"] > 0.01
    v["spacing"].backward()
    assert torch.isfinite(q.grad).all() and q.grad.abs().max() > 0


def test_rotated_target_and_empty_batch():
    x = torch.tensor([[0.0, 0.0], [40.0, 0.0], [40.0, 40.0]])
    y = (x / 120).asinh()
    for idx in (torch.tensor([[0, 1], [1, 2]]), torch.tensor([[0, 1]])):
        pairs = pair_indices(base.topology([3], idx, 3))
        z = penalties(torch.stack((-x[:, 1], x[:, 0]), 1) + 60, y, pairs)
        assert all(float(t) < 1e-10 for t in z.values())
