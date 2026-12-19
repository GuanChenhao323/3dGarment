import pytest
import torch
from train_count_balance import frequency, losses
from train_typed_links import Slots, marginal_loss


def test_weights():
    keys = [("a",), ("a", "a")]
    vocab = [[(), (1, 1), (1, 1, 1, 1)], [(), ((0, 1, 0),), ((0, 1, 0), (2, 3, 1))]]
    w, r = frequency(keys, vocab, torch.tensor([[1, 4]] * 4 + [[2, 5]]))
    assert r["cells"] == 2 and r["singletons"] == 1
    assert w[-1] == 2 * w[0] and w.mean().item() == pytest.approx(1)
    with pytest.raises(ValueError):
        frequency(keys, vocab, torch.tensor([[1, 5]]))


@pytest.mark.parametrize("arm", ["typed", "marginal", "shuffled"])
def test_weight_one(arm):
    torch.manual_seed(12)
    model = Slots(5, [[0, 1, 2], [0, 1]])
    model.eval()
    x = torch.randn(3, 5)
    parent = torch.tensor([0, 1, 1, 2, 3])
    y = torch.tensor([[0, 3], [1, 4], [2, 4]])
    if arm == "marginal":
        y = parent[y]
        orig = marginal_loss(model, x, y, parent, 4)
    else:
        orig = model.loss(x, y)
    per = losses(model, x, y, parent, 4, arm)
    assert per.shape == (3,) and torch.equal(per.mean(), orig)
    params = list(model.parameters())
    assert all(
        torch.equal(a, b)
        for a, b in zip(
            torch.autograd.grad(orig, params),
            torch.autograd.grad(per.mean(), params),
            strict=True,
        )
    )
