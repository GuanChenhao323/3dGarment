import pytest
import torch

from experiments.structure import contact_numbers as m


def test_retain_expanded_order_and_donor():
    graph = {
        "panels": [
            {"name": "a", "edges": [1, 1, 1]},
            {"name": "b", "edges": [1, 1, 1]},
        ],
        "stitches": [[["a", 1], ["b", 1], 0], [["a", 2], ["b", 2], 1]],
    }
    ops = [["seam_equal", ["b", 2], ["a", 2]], ["gather", ["b", 1], ["a", 1], 1.4]]
    assert m.unpack(graph, ops)[1] == [["gather", 1, 1.4], 0]
    readers = {
        k: (m.train.model.Predictor(), torch.zeros(100), torch.ones(100))
        for k in m.train.model.ARMS
    }
    out = m.free_numbers(graph, ops, readers, torch.ones(256), torch.zeros(256))
    assert out["original"] == ops
    assert all(z[0] == ops[0] and z[1][:3] == ops[1][:3] for z in out.values())
    with pytest.raises(ValueError):
        m.unpack(graph, [ops[0], ops[0]])
