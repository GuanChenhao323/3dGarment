import math

import pytest
from audit_shape_area import area

from sewable.core.geometry import Arc, Line, QuadBezier


def test_signed_area_survives_translation_and_accepts_curves():
    a, b, c = [20, 10], [22, 10], [20, 12]
    assert area([Line(a, b), Line(b, c), Line(c, a)]) == pytest.approx(2)
    assert area([Line(a, b), QuadBezier(b, [21, 11], a)]) == pytest.approx(2 / 3)
    assert area([Arc(a, b, 1), Line(b, a)]) == pytest.approx(-math.pi / 2)
