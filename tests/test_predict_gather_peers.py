import torch
from predict_gather_peers import MODES, amounts
from train_gather_peers import Peers


def test_excludes_unproposed_sides():
    heads = {m: Peers().eval() for m in MODES}
    x = torch.randn(4, 2, 392)
    c = [0, ["gather", 0, 1.4], 0, ["gather", 1, 1.5]]
    with torch.no_grad():
        r, g = amounts(c, x, heads, 1)
        assert g["slots"] == [1, 3] and g["pairs"] == [[0, 1]]
        x[[0, 2]] = 5
        x[1, 1] = -4
        x[3, 0] = 8
        assert amounts(c, x, heads, 1) == (r, g)
        assert amounts([0] * 4, x, heads, 1) == ({m: [0] * 4 for m in MODES}, {})
        for v in r.values():
            assert v[0] == v[2] == 0 and v[1][1] == 0 and v[3][1] == 1
