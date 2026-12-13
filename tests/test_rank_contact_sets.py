import torch
from rank_contact_sets import choose, soft


def test_unknown_penalized():
    x = torch.tensor([1.0, 0.0])
    assert soft({3}, {3: 0}, x) == 1
    assert soft({3, 5}, {3: 0}, x) == 2 / 3
    assert soft(set(), {}, torch.zeros(2)) == 0
    assert all(v is None for v in choose([], {}, {}).values())
