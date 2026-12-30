import pytest
import torch

from experiments.structure import predict_design_actions as m


def test_whole_intersection_and_conflict():
    groups = {
        "left": {
            "ids": [0, 1, 3],
            "intervals": [[1.1, 1.2], [1.18, 1.28], [1.101, 1.104]],
        },
        "right": {"ids": [0, 1], "intervals": [[1.21, 1.23], [1.15, 1.2]]},
    }
    ids, lay, y = m.fit.targets(groups, 4, {"left": 1.15, "right": 1.22})
    assert ids.tolist() == [0, 1, 3]
    assert lay.tolist() == [[1, 1], [1, 1], [1, 0]]
    assert torch.nonzero(y[0]).flatten().tolist() == [0]
    assert torch.nonzero(y[1]).flatten().tolist() == [9, 10, 11]
    assert y[2].sum() == 0
    with pytest.raises(ValueError, match="Duplicate"):
        m.fit.targets(
            {"x": {"ids": [0, 0], "intervals": [[1.2, 1.3]] * 2}}, 1, {"x": 1.2}
        )


def test_keep_and_forced_actions_on_same_logits():
    x = torch.zeros(192)
    assert m.select(x) == 0
    assert m.select(x, True) == 1
    x[55] = x[80] = 1
    assert m.select(x) == 55
    x[110] = float("nan")
    with pytest.raises(ValueError, match="logits"):
        m.select(x)


def test_no_variable_means_no_change():
    row = {"codes": {"median": [0], "visual": [0]}, "groups": [], "variable": []}
    out = m.generate(1, row, {}, None, {})
    assert not out["choices"]
    assert all(v == [0] for v in out["codes"].values())
