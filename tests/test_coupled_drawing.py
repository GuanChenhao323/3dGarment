import sys
from pathlib import Path

import numpy as np
import pytest

from sewable.gen.schema import _decode_edge

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from coupled_drawing import design, draw, fit, vertex_grad


@pytest.mark.parametrize(
    "tok",
    [
        ["line"],
        ["arc", 2.5],
        ["arc", -48.2],
        ["quad", [3, 8]],
        ["cubic", [8, 3], [-4, 10]],
    ],
)
def test_drawing_gradient(tok):
    s = np.array([3.0, 2.0])
    e = np.array([39.0, 26.0])
    _, a, b = vertex_grad(tok, s, e)
    for g, v in [(a, s), (b, e)]:
        for i in range(2):
            h = 1e-4
            v[i] += h
            hi = _decode_edge(tok, s, e).length()
            v[i] -= 2 * h
            lo = _decode_edge(tok, s, e).length()
            v[i] += h
            assert g[i] == pytest.approx((hi - lo) / (2 * h), abs=1e-5)


def test_neighborhood_respects_budgets():
    g = {"panels": []}
    data = {}
    for name, width in (("a", 134), ("b", 100)):
        v = np.array([[0, 0], [width, 0], [width, 100], [0, 100]], float)
        d = np.zeros_like(v)
        d[1:3, 0] = 50
        g["panels"].append({"name": name, "verts": v.tolist(), "edges": [["line"]] * 4})
        data[name] = (np.array([0.5, 0.5]), np.stack((d, -d)), v)
    pre = design(g, data)
    eq = ["seam_equal", ["a", 0], ["b", 0]]
    alt, motion = draw(g, data, fit([eq], pre))
    x, y = [p["verts"][1][0] for p in alt["panels"]]
    assert abs(x - y) <= 2 and 0 < motion <= 40
    assert draw(g, data, fit([["gather", ["a", 0], ["b", 0], 1.34]], pre))[1] == 0
