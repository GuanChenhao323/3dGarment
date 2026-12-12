import numpy as np
import pytest
from adjust_metric_edges import curve, draw, linearize

from sewable.check.seamline import seam_line_residual


def example():
    p = {
        "name": "x",
        "verts": [[0.0, 0.0], [20.0, 0.0], [20.0, 10.0], [0.0, 10.0]],
        "edges": [["line"]] * 4,
    }
    return {
        "meta": {"n_panels": 1, "n_stitches": 2},
        "panels": [p],
        "stitches": [[["x", 0], ["x", 2], False], [["x", 1], ["x", 3], False]],
    }


def test_jacobian():
    v = np.array([[0.0, 0.0], [50.0, 0.0], [60.0, 20.0]])
    i = np.array([0, 1])
    j = np.array([1, 2])
    k = np.array([1.0, 1.2])
    r = np.array([1.3, 1.0])
    z = np.array([41.0])
    dx = np.arange(7) * 1.0e-6
    f, J = linearize(v, i, j, k, r, z)
    h, _ = linearize(v + dx[:6].reshape(-1, 2), i, j, k, r, z + dx[6:])
    assert h - f == pytest.approx(J @ dx, abs=1e-10)


def test_shared_scalar_recovers_closure():
    g = example()
    q, proof = draw(g, [[100.0, 20.0], [10.0, 10.0]], [0, 0])
    p = q["panels"][0]
    assert proof["steps"] > 0 and proof["initial"][0] != proof["finished"][0]
    assert curve(p, 0).length() == pytest.approx(curve(p, 2).length())
    assert q["stitches"] == g["stitches"] and g["panels"][0]["verts"][1][0] == 20.0


@pytest.mark.parametrize("side", [0, 1])
def test_directed_gather(side):
    g = example()
    q, proof = draw(g, [[20.0, 25.0], [10.0, 10.0]], [["gather", side, 1.25], 0])
    p = q["panels"][0]
    a, b = [curve(p, j).length() for j in (0, 2)]
    if side:
        a, b = b, a
    assert b == pytest.approx(proof["finished"][0])
    assert seam_line_residual("gather", a, b, 1.25) < 1e-4
