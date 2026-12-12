import numpy as np
import pytest

torch = pytest.importorskip("torch")
from anonymous_pattern import CLOSE, END, FREE, OPEN, SCALE, draw
from predict_stitch_vertex import redraw


def test_only_vertex_coordinates_change():
    tokens = [OPEN, FREE, CLOSE, FREE, END]
    kinds = [0] * 5
    v = torch.zeros((5, 14))
    v[:4, :2] = torch.tensor([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    g, _ = draw(tokens, kinds, np.sinh(v.numpy().astype(float)) * SCALE)
    mask = torch.tensor([True] * 4 + [False])
    a = redraw(g, tokens, kinds, v, mask, v[:4, :2])
    assert a == {"status": "ok", "geometry": g}
    b = redraw(g, tokens, kinds, v, mask, v[:4, :2] * 0.9)
    assert b["geometry"]["panels"] != g["panels"]
    assert b["geometry"]["stitches"] == g["stitches"]
    with pytest.raises(ValueError):
        redraw(g, tokens, kinds, v, mask, v[:3, :2])
