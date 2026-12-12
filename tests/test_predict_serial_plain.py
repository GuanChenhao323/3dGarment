import copy

import pytest

torch = pytest.importorskip("torch")
from anonymous_model import Anonymous
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN
from predict_serial_plain import cross, render
from train_serial_plain import Plain


def test_geometry_independent_of_crossing():
    torch.manual_seed(2)
    net = Plain(10).eval()
    x = torch.randn(1, 10)
    path = {
        "actions": [OPEN + 2, FREE, FREE, NEXT, CLOSE, FREE, FREE, END],
        "status": "ok",
    }
    row = render(net, x, path, 1)
    assert row["status"] == "ok"
    before = copy.deepcopy(row)
    fitted = Anonymous(10).eval()
    with torch.no_grad():
        fitted.intent.weight.zero_()
        fitted.intent.bias.zero_()
        fitted.intent.bias[0] = 1
    result = cross({"program": fitted}, x, path, row)
    assert result["visual_program"] == [0]
    with torch.no_grad():
        fitted.intent.bias[3] = 2
    new = cross({"program": fitted}, x, path, row)
    assert new["visual_program"] != result["visual_program"] and row == before
    row["geometry"]["stitches"][0][-1] = 1
    with pytest.raises(ValueError):
        cross({"program": fitted}, x, path, row)


def test_limit_kept():
    path = {"status": "limit"}
    r = render(None, None, path, 8)
    assert r == cross({}, None, path, r) == {"rank": 8, "status": "limit"}
