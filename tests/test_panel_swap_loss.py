import pytest
import torch

from experiments.structure import panel_swap_loss as swap


def test_swapped_pair_with_unrelated_garment():
    y = torch.tensor([[0.0, 0.0], [8.0, 0.0], [0.0, 8.0]]).repeat(3, 1)
    y[3:6] *= 5
    y[6:] *= 5
    idx = torch.empty((0, 2), dtype=torch.long)
    top = swap.feedback.base.topology([3, 3, 3], idx, 9)
    s = swap.support(y, top)
    torch.testing.assert_close(s, swap.support(y[top[1]] + 32, top))
    pairs = swap.comparisons(s, [2, 1])
    assert pairs[0].tolist() == [0] and pairs[1].tolist() == [1]
    assert pairs[2].item() <= 6
    torch.testing.assert_close(swap.costs(s, s, pairs), torch.zeros(2))
    wrong = s[[1, 0, 2]].clone().requires_grad_()
    a, b = swap.costs(wrong, s, pairs)
    assert a > 0 and b > 0
    b.backward()
    assert wrong.grad.isfinite().all() and wrong.grad[:2].abs().sum() > 0
    assert not wrong.grad[2].any()
    assert not len(swap.comparisons(s, [1, 2])[0])
    assert not len(swap.comparisons(s, [1, 1, 1])[0])
    with pytest.raises(ValueError):
        swap.comparisons(s, [1, 1])


def test_margin_and_null_cases():
    s = torch.tensor([[0.0], [8.0], [30.0]])
    pairs = swap.comparisons(s, [3])
    assert pairs[2].tolist() == [4, 6, 6]
    q = swap.costs(s[[1, 0, 2]], s, pairs)
    assert q[1].item() == pytest.approx(8 / 120)
    assert not swap.costs(s, s, swap.comparisons(s, [1, 1, 1])).any()
    assert (
        swap.objective(torch.ones(7), "swap") - swap.objective(torch.ones(7), "point")
        == 1
    )
