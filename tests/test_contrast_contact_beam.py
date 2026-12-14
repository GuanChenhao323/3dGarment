import torch
from contrast_contact_beam import choose, objective, words


def test_permuting_panels_rotating_and_swapping_preserves_neighborhood():
    a = ({"a": 4, "b": 5}, [(("a", 0), ("b", 0), 0), (("b", 1), ("b", 2), 1)])
    b = ({"c": 5, "d": 4}, [(("c", 4), ("c", 3), 1), (("c", 2), ("d", 1), 0)])
    assert words(a) == words(b)
    b[1][0] = (("c", 4), ("c", 3), 0)
    assert words(a) != words(b)


def test_tie_score_uses_mean_and_empty_stays_empty():
    beam = [{"actions": [0], "logp": -1}, {"actions": [0, 1], "logp": -1.5}]
    assert choose(beam, [0.3, 0.3]) == 1
    assert choose([], []) is None


def test_identical_graphs_get_equal_target_mass():
    ids = torch.tensor([2, 2, 3])
    v = torch.tensor([[1.0, 2.0, 0.0], [2.0, 2.0, 1.0], [0.0, 1.0, 4.0]])
    assert torch.allclose(objective(v, ids), objective(v[:, [1, 0, 2]], ids))
