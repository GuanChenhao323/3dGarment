import pytest
import torch

from experiments.structure import predict_panel_amounts as m


def test_decode():
    v = [0, ["gather", 1, 1.5], ["gather", 0, 1.2]]
    indices = {k: [0, m.src.K - 1] for k in m.ARMS[1:]}
    out = m.decisions(v, indices)
    assert out["original"] == v
    for k in m.ARMS[1:]:
        assert out[k][0] == 0
        assert out[k][1][1] == 1 and out[k][2][1] == 0
        assert out[k][1][2] == pytest.approx(1.1)
        assert out[k][2][2] == pytest.approx(3.0)
    with pytest.raises(ValueError):
        m.decisions(v, {**indices, "edge": [-1, 0]})


def test_inference_only_pooling():
    a = torch.zeros(3, m.src.K)
    a[0, 1] = 10
    a[1, 2] = 10
    a[2, 3] = 30
    assert m.median(a) == [1, 2, 3]
    assert m.median(m.fit.pool(a, torch.tensor([0, 1, 0]))) == [3, 2, 3]
