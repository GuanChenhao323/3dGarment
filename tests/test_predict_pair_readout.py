import numpy as np
import pytest

torch = pytest.importorskip("torch")
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN, SCALE, draw
from predict_anonymous import trajectory
from predict_pair_readout import predict
from train_pair_readout import Relation, encode
from train_serial_plain import Plain


def test_single_backbone():
    torch.manual_seed(1212)
    tokens = [OPEN + 2, FREE, FREE, NEXT, CLOSE, FREE, FREE, END]
    net = Plain(48).eval()
    x = torch.randn(1, 48)
    _, k, v = encode(net, x, trajectory(tokens)[None], torch.tensor([len(tokens)]))
    g, _ = draw(
        tokens, k[0].argmax(1).tolist(), np.sinh(v[0].numpy().astype(float)) * SCALE
    )
    d = {"rank": 1, "status": "ok", "geometry": g}
    models = {"program": Relation().eval(), "opener": Relation().eval()}
    path = {"actions": tokens, "status": "ok"}
    r = predict(net, models, x, path, d, 1)
    assert len(r["program"]) == len(r["opener"]) == 1
    with pytest.raises(ValueError):
        predict(net, models, x, path, dict(d, geometry={}), 1)
    failed = {"rank": 1, "status": "limit"}
    assert predict(None, None, None, failed, failed, 1) == failed
