import math

import pytest
import torch

from scripts.train_prevalence_control import assign, counts


def test_thresholds_and_direction():
    obs = torch.tensor(
        [[0.0, 0.0], [2, 0.04], [4, 0.4], [3, 0.11], [1, 0.03], [1, 0.04]]
    )
    out, info = assign(obs, [3, 2, 1])
    assert counts(out) == [3, 2, 1]
    assert out[:, 0].tolist() == [0, 2, 4, 1, 0, 0]
    assert info["ease_clipped"] == 1
    assert info["boundaries"][1]["equal"] == 2 and info["boundaries"][1]["taken"] == 1
    assert float(out[3, 1]) == pytest.approx(math.log(1.1))
    assert torch.equal(obs[2], out[2])


def test_zero_cannot_supply_direction():
    with pytest.raises(ValueError):
        assign(torch.zeros(2, 2), [1, 1, 0])
