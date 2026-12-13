import torch
from train_action_family import family


def test_probability_sum():
    z = torch.zeros(4, 13, requires_grad=True)
    loss = family(z, torch.tensor([4, 6, 11, -1]))
    assert torch.isclose(loss, -torch.tensor([1 / 13, 4 / 13, 4 / 13]).log().mean())
    loss.backward()
    assert not z.grad[-1].any()
    assert torch.all(z.grad[1, 5:9] < 0) and torch.all(z.grad[2, 9:] < 0)
