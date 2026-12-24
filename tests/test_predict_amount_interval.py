import pytest
import torch

from experiments.structure.predict_amount_interval import fit, predict


@torch.no_grad()
def test_input_order_and_donor():
    rec = {
        "entries": {"separate": {"rules": [["gather", 1, 1.5]]}},
        "free": {"before": [[20.0, 30.0]]},
    }
    raw = {"drawings": {"k": rec}, "owners": {"joint": "k"}}
    vals = {"original": 1.5, "fixed": 1.1, "lookup": 1.3, "geometry": 1.4, "image": 1.9}

    def pack(v):
        return {"pred": [{"stitch": 0, "side": 1, "n": 20, "values": v}]}

    z = pack(vals)
    c = pack({**vals, "image": 1.7})
    heads = {k: fit.Mixer(w).double() for k, w in fit.WIDTH.items()}
    a = predict(heads, raw, z, c)[0]
    assert a["side"] == 1 and a["values"]["original"] == 1.5
    assert a["values"]["uniform"] == pytest.approx(8.9 / 6)
    assert a["values"]["mean4"] < a["values"]["mean6"]
    rec["entries"]["separate"]["rules"][0][1] = 0
    with pytest.raises(ValueError):
        predict(heads, raw, z, c)
