import torch

from experiments.structure import predict_height_controls as m


def test_unidentified_labels_cannot_change_structure_if_swapped():
    x = torch.tensor([[0.0, 2.0, 1.0]])
    parent = torch.tensor([0, 1, 1])
    a = m.structural("marginal", x, parent, 2)
    assert torch.equal(a, m.structural("marginal", x[:, [0, 2, 1]], parent, 2))
    assert torch.equal(a, m.structural("direct", a, parent, 2))


def test_counts_keep_empty_options_and_first_tie():
    c = m.training_counts([[], [([0], [], 4), ([1], [], 4)], [], [([3], [], 5)]])
    assert c.tolist() == [0, 4, 4, 0, 5] and c[:3].argmax() == 1
