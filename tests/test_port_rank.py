import numpy as np
import torch
from train_port_rank import contrast, neighbors, pack


def test_no_self_including_tied_images():
    ids = neighbors(torch.ones(13, 4))
    assert ids.shape == (13, 8)
    assert all(i not in row and len(set(row)) == 8 for i, row in enumerate(ids))


def test_packed_contrast_matches_complete_graph_softmax_and_gradient():
    z = torch.tensor([[2.0, 1.0, 0.0, 4.0], [3.0, 2.0, 1.0, 0.0]], requires_grad=True)
    ops, valid = pack([[((0, 1), (3, 2)), ((3, 2),)], []])
    loss = contrast(z, ops, valid)
    logits = torch.stack([z[0, 0] + z[0, 3], z[0, 1] + z[0, 2], z[0, 0] + z[0, 2]])
    expected = -logits.log_softmax(0)[0] / 2
    torch.testing.assert_close(loss, expected)
    grad = torch.autograd.grad(loss, z)[0]
    torch.testing.assert_close(grad, torch.autograd.grad(expected, z)[0])
    assert not np.any(grad[1].numpy())
