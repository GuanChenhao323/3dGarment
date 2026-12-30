import pytest
import torch

from experiments.structure import inventory_loss as loss


def test_category_invariants():
    k = ("a", "b")
    bundle = [(0, 1, 0)] * 3
    assert loss.category(("a",), [0, 0, 0], [], "inventory") == (1, 0)
    assert loss.category(("a",), [], [], "inventory") is None
    assert (
        loss.category(k, bundle, [1, 5, 0], "program")
        == loss.category(("u", "u"), bundle, [0, 4, 2], "program")
        == (2, 1, 1, 1)
    )
    assert loss.category(k, bundle, [1, 5, 0], "inventory") == (2, 3)
    with pytest.raises(ValueError, match="Missing"):
        loss.category(k, bundle, [0], "program")


def test_cross_slot_exchange_and_program_refinement():
    keys = [("a", "b"), ("c", "d")]
    opts = [[[], [(0, 0, 0)]]] * 2
    entries = [([0], [], 1), ([5], [], 1)]
    bank = [[], entries, [], entries]
    # Batches with the same bundle total but swapped slots or changed commands.
    prob = torch.tensor(
        [[1.0, 0, 0, 0, 1, 0], [0.0, 0, 1, 1, 0, 0]], requires_grad=True
    )
    target = torch.tensor([[1, 3], [1, 3]])
    vals = []
    for k in loss.ARMS:
        code, n = loss.grouping(keys, opts, bank, k)
        vals.append(loss.penalty(prob, target, code, n))
    assert [v.tolist() for v in vals] == [[1, 0], [0, 0], [0, 1]]
    sum(v.mean() for v in vals).backward()
    assert torch.isfinite(prob.grad).all()


def test_grouped_penalty_matches_direct_sum():
    x = torch.tensor([[0.25, 0.75, 0.6, 0.4]], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([[0, 3]])
    code = torch.tensor([0, 1, 0, 1])
    p = loss.penalty(x, y, code, 2)
    assert p.item() == pytest.approx(0.5 * 0.15**2)
    assert torch.autograd.gradcheck(lambda z: loss.penalty(z, y, code, 2), x)
