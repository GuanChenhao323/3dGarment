import torch
from choose_garment_modes import K, probability, select


def test_two_orderings_and_no_gather():
    priors = torch.tensor([[0.1, 0.7, 0.2]], dtype=torch.double).expand(3, -1)
    law = torch.zeros((3, 2, K), dtype=torch.double)
    law[:, :, 0] = 1
    x = torch.tensor(
        [[110.0, 100.0], [100.0, 110.0], [110.0, 110.0]], dtype=torch.double
    )
    assert torch.allclose(probability(priors, law, x), priors[0, [1, 2, 0]])
    assert torch.allclose(
        probability(priors[:, [0, 2, 1]], law, x.flip(1)), priors[0, [1, 2, 0]]
    )


def test_cut_then_value_then_prior():
    v = {"cut": 0, "log": -2, "role": -2, "sum": 1}
    assert select(
        [0.3, 0.4, 0.1, 0.2], [v, {**v, "cut": 1, "log": -1}, {**v, "sum": 2}, {}]
    ) == {"log": 0, "role": 0, "sum": 2}
    assert select([0.4, 0.6], [{}, {}])["log"] == 1
