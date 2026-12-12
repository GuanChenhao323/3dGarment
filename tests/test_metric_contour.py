import numpy as np
import pytest
from metric_contour import ClosureError, carry, chords, close, curve, render, shared

from sewable.check.seamline import seam_line_residual


def test_projection():
    assert shared(48, 75, 0) == pytest.approx((60, 60))
    for kind, val in (("gather", 1.4), ("ease", 0.2)):
        for side in (0, 1):
            a, b = shared(40, 80, [kind, side, val])
            u, v = (a, b) if side == 0 else (b, a)
            assert seam_line_residual(kind, u, v, val) < 1e-9
            assert a * b == pytest.approx(3200.0)
            assert shared(a, b, [kind, side, val]) == pytest.approx((a, b))
            assert shared(80, 40, [kind, 1 - side, val]) == pytest.approx((b, a))
    assert shared(55, 50, ["ease", 0, 0.15]) == pytest.approx((55, 50))


def test_closed_update():
    a = np.array([[0.0, 0.0], [40.0, 0.0], [40.0, 60.0], [0.0, 60.0]])
    d = np.array([52.0, 40.0, 35.0, 60.0])
    v = close(a, d, np.ones(4, bool))
    assert v.mean(0) == pytest.approx(a.mean(0))
    assert np.linalg.norm(chords(v), axis=1) == pytest.approx(d)
    with pytest.raises(ClosureError, match="polygon"):
        close(a, np.array([100.0, 20.0, 30.0, 10.0]), np.ones(4, bool))
    w = close(
        a, np.array([100.0, 20.0, 30.0, 10.0]), np.array([True, True, True, False])
    )
    assert np.linalg.norm(chords(w), axis=1)[:3] == pytest.approx([100.0, 20.0, 30.0])


@pytest.mark.parametrize(
    "edge",
    [
        ["line"],
        ["quad", [2.0, 12.0]],
        ["cubic", [5.0, 6.0], [-8.0, 3.0]],
        ["arc", -10.0],
    ],
)
def test_similarity(edge):
    piece = {
        "name": "x",
        "verts": [[0.0, 0.0], [60.0, 0.0], [60.0, 50.0], [0.0, 50.0]],
        "edges": [edge, ["line"], ["line"], ["line"]],
    }
    x = curve(piece, 0).length()
    g, motion = render({"panels": [piece]}, {("x", 0): x * 1.2, ("x", 3): 48.0})
    assert motion > 0 and curve(g["panels"][0], 0).length() == pytest.approx(1.2 * x)
    edge2 = carry(edge, np.array([60.0, 0.0]), np.array([0.0, 120.0]))
    moved = {
        **piece,
        "verts": [[0.0, 0.0], [0.0, 120.0], [5.0, 150.0], [10.0, -10.0]],
        "edges": [edge2, *piece["edges"][1:]],
    }
    assert curve(moved, 0).length() == pytest.approx(x * 2)
