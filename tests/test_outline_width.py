import numpy as np

from experiments.structure import outline_width as m
from sewable.core.geometry import Arc, CubicBezier, Line, QuadBezier


def poly(p):
    return [Line(a, b) for a, b in zip(p, np.roll(p, -1, axis=0), strict=True)]


def pack(*examples):
    return tuple(
        np.stack(v) for v in zip(*(m.signature(e) for e in examples), strict=True)
    )


def test_motion_and_scale():
    p = np.array([[0, 0], [164, 12], [203, 49], [88, 191], [0, 81]], float)
    s = pack(poly(p))
    for a in [0.00432, 0.82, 1.2771]:
        c, w = np.cos(a), np.sin(a)
        for sign in (1, -1):
            y = p @ np.array([[c, -w], [sign * w, sign * c]])
            target = pack(poly(y + 427), poly(3.1 * y + 29))
            low, high = m.bounds(s, target, 0)
            scale = np.array([[1], [3.1]])
            assert np.all((low <= scale) & (high >= scale))
            rigid, free = m.candidates(s, target, 0)
            assert free.all() and rigid[:, 0].tolist() == [True, False]


def test_curves_and_subdivision():
    a, b, c = np.array([[7, 0], [21, 153], [197, 9]], float)
    d, e = (a + b) / 2, (b + c) / 2
    f = (d + e) / 2
    q = QuadBezier(a, b, c)
    original = pack([q, Line(c, a)])
    split = pack([QuadBezier(a, d, f), QuadBezier(f, e, c), Line(c, a)])
    assert m.candidates(original, split, 0)[0].all()
    for edge in [q, Arc(a, c, 150, True), CubicBezier(a, b, c, a)]:
        p = m.samples(edge)
        for i, x in enumerate(np.linspace(0, 1, 2 * len(p) - 1)[1::2]):
            assert np.linalg.norm(edge.point(x) - (p[i] + p[i + 1]) / 2) <= m.TOL + 1e-9


def test_one_sided_exclusion():
    s = pack(poly([[0, 0], [100, 0], [100, 100], [0, 100]]))
    t = pack(
        poly([[0, 0], [100, 0], [100, 100], [50, 36], [0, 100]]),
        poly([[0, 0], [10, 0], [10, 100], [0, 100]]),
    )
    prev = None
    for h in (0, 3, 10, 20, 100):
        x, y = m.candidates(s, t, h)
        assert x[0, 0] and np.all(x <= y)
        if h <= 10:
            assert not y[1, 0]
        if prev is not None:
            assert np.all(prev <= np.stack([x, y]))
        prev = np.stack([x, y])
    assert prev.all()
