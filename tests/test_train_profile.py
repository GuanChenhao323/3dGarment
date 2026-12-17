import numpy as np
import pytest
import torch
from train_profile import labels, network


def test_whole_histograms_shuffled_and_identical_output_widths():
    y = np.array([[2, 0, 0], [0, 4, 0], [2, 0, 2], [1, 2, 1]])
    w, t = labels(y)
    assert w["profile"] == [2, 4, 2] and sum(w["totals"]) == 8
    assert t["totals"].sum(1).tolist() == [2, 6, 6, 6]
    assert sorted(t["profile"].tolist()) == sorted(t["shuffled"].tolist())
    assert network(5, 8)(torch.zeros((2, 5))).shape == (2, 8)
    pilot, small = labels(y, 2)
    assert pilot == w and small["profile"].shape == (2, 8)
    y[0, 1] = 1
    with pytest.raises(ValueError):
        labels(y)
