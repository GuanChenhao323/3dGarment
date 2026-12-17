import torch
from train_rivals import hinge, opponents


def test_rivals_skip_identical_profiles_and_wrap():
    x = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.9, 0.1]])
    y = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    assert opponents(x, y, "closest").tolist() == [3, 3, 3, 0]
    assert opponents(x, y, "cyclic").tolist() == [2, 2, 3, 0]
    assert opponents(x, y * 0, "closest").tolist() == list(range(4))


def test_margin_matches_expected_count_cost_and_ignores_missing():
    y = torch.tensor([[1.0, 0.0]])
    x = torch.logit(torch.tensor([[0.2, 0.9]]))
    assert hinge(x, y, 1 - y, [1, 1]).allclose(torch.tensor(1.2))
    assert hinge(x, y, y, [1, 1]) == 0
    assert hinge(x, y, torch.zeros_like(y), [2]) == 0
