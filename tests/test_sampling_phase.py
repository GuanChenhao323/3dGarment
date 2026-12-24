import numpy as np
import pytest
import torch

from experiments.structure.sampling_phase import grid, transition
from sewable.eval.metrics import resample_closed


def test_identical_base_and_fixed_increment():
    p = np.array([[0.0, 0.0], [32.0, 0.0], [32.0, 32.0], [0.0, 32.0]])
    x = resample_closed(p)
    assert np.array_equal(grid(p, x, 0), x)
    for q in range(4):
        y = grid(p, x, q)
        assert len(y) == len(x) and np.allclose(y[0], [q / 2, 0])
    with pytest.raises(ValueError):
        grid(p, x + 1, 0)


def test_same_graph_after_two_swaps():
    adj = torch.eye(4, dtype=torch.long).roll(2, dims=0)
    z = transition(adj, [0, 1, 2, 3], [1, 0, 3, 2], {(0, 1)})
    assert z["changed"] and z["compatible"] and not z["loss"]
    assert z["slots"] == 4 and z["link_slots"] == 2 and z["touch"]


def test_graph_change_and_invalid_matching():
    adj = torch.diag(torch.arange(3))
    a, b = [0, 1, 2], [1, 0, 2]
    assert transition(adj, a, b, set())["loss"]
    assert transition(adj, b, a, set())["gain"]
    with pytest.raises(ValueError):
        transition(adj, b, [0, 0, 2], set())
