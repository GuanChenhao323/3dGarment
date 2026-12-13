import pytest
import torch
from train_design_pool import metric_loss, pool
from train_reachable_vertex import penalty


def test_averages_with_unequal_sizes():
    x = torch.tensor([0.0, 0.3, 0.5], requires_grad=True)
    for key, want, grad in (
        ("seam", 0.7 / 3, [0, 1 / 3, 1 / 3]),
        ("design", 0.2875, [0, 0.25, 0.5]),
        ("worst", 0.35, [0, 0.5, 0.5]),
    ):
        x.grad = None
        y = pool(x, [2, 1], key)
        assert y.item() == pytest.approx(want)
        y.backward()
        torch.testing.assert_close(x.grad, torch.tensor(grad))


def test_reject_malformed_groups():
    for n in ([], [0, 1], [2]):
        with pytest.raises(ValueError):
            pool(torch.ones(1), n, "design")


def test_tied_max_and_no_crossing():
    v = torch.tensor([0.2, 0.2, 0.4], requires_grad=True)
    pool(v, [2, 1], "worst").backward()
    torch.testing.assert_close(v.grad, torch.tensor([0.25, 0.25, 0.5]))


def test_seam_equivalence():
    xy = torch.tensor(
        [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [5.0, 0.0], [6.0, 0.0]], requires_grad=True
    )
    idx = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 4]])
    k = torch.tensor([0, 1, 2, 3])
    c = torch.ones((4, 4))
    y = torch.tensor([[0.0, 0.0], [3.0, 0.2]])
    args = xy, idx, k, c, y
    a = metric_loss(*args, [1, 1], "seam")
    b = penalty(*args, 10.0)
    torch.testing.assert_close(a, b, atol=0, rtol=0)
    torch.testing.assert_close(
        torch.autograd.grad(a, xy)[0], torch.autograd.grad(b, xy)[0], atol=0, rtol=0
    )
