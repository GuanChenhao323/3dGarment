import numpy as np
import torch

from experiments.structure.incident_transfer import evidence, fuse, model, role


def test_actual_slot_order_and_geometric_average():
    bank = [[([0, 0], [0, 0], 1), ([1, 6], [0.04, 0.2], 1)]]
    rows = [{"idx": 0, "slots": [1, 0], "probs": [0.75, 0.25]}]
    vals = np.zeros((2, 5))
    vals[1, 1] = 0.03
    vals[0, 4] = 1.45
    for f in (2.0, 4.0):
        logp = np.zeros((2, 5))
        logp[1, 1] = logp[0, 4] = np.log(f)
        med, grid, j = fuse(rows, bank, logp, vals)
        assert j == [int(f > 3)]
        if f > 3:
            assert grid == [["gather", 1, 1.45], ["ease", 0, 0.03]]
            assert list(map(role, med)) == [4, 1]


def test_swapping_operands_reverses_likelihood_and_grid():
    net = model.Reader().eval()
    x = torch.arange(200.0).reshape(2, 2, 50) % 7
    context = (net, torch.zeros(50), torch.ones(50))
    _, p, v = evidence(x, "incident", context)
    _, r, w = evidence(x.flip(1), "incident", context)
    assert np.allclose(p, r[:, [0, 2, 1, 4, 3]])
    assert np.array_equal(v, w[:, [0, 2, 1, 4, 3]])
