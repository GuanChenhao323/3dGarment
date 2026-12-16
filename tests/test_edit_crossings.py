import numpy as np
from check_edit_crossings import intersections

from sewable.core.geometry import CubicBezier, Line, QuadBezier


def line(a=0, b=1):
    return Line(np.array([a, 0.0]), np.array([b, 0.0]))


def test_transverse_and_exterior_roots():
    # Signed heights trace (t-.25)(t-.75).
    q = QuadBezier(*np.array([[0, 0.1875], [0.5, -0.3125], [1, 0.1875]]))
    assert intersections(line(), q) == 2
    assert intersections(line(0.5, 1), q) == 1
    assert intersections(line(0.25, 0.75), q) == 0
    assert intersections(line(1, 0), q.reversed()) == 2
    assert intersections(line(1, 2), q) == 0
    c = CubicBezier(*np.array([[0, -1.0], [1 / 3, 2.0], [2 / 3, -2.0], [1, 1.0]]))
    assert intersections(line(), c) == 3


def test_contact_and_coincidence_are_not_crossings():
    for ys in ([0.25, -0.25, 0.25], [0, 0, 0], [0, -1, -0.5]):
        q = QuadBezier(*np.column_stack(([0, 0.5, 1], ys)))
        assert intersections(line(), q) == 0
