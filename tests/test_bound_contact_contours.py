import json
import math

import numpy as np
import pytest
from bound_contact_contours import stretch
from grade_contact_contours import verify_content

from sewable.core.geometry import Arc, CubicBezier, Line, QuadBezier


def test_composed_budgets():
    s, e = np.array([0.0, 0.0]), np.array([100.0, 0.0])
    assert stretch(Line(s, e)) == (30.0, 170.0)
    assert stretch(Arc(s, e, 51)) == (0.0, math.inf)
    assert stretch(Line(s, s)) == (0.0, math.inf)


def test_similarity_then_fixed_controls_inside_interval():
    rng = np.random.default_rng(33)
    for shape in (Line, QuadBezier, CubicBezier):
        for _ in range(32):
            v = (
                rng.normal(size=({Line: 2, QuadBezier: 3, CubicBezier: 4}[shape], 2))
                * 120
            )
            lower, upper = stretch(shape(*v))
            a, b = v[[0, -1]] + rng.uniform(-12.5, 12.5, size=(2, 2))
            z = complex(*(b - a)) / complex(*(v[-1] - v[0]))
            points = (
                np.array(
                    [[w.real, w.imag] for w in (complex(*(x - v[0])) * z for x in v)]
                )
                + a
            )
            points[[0, -1]] += rng.uniform(-5, 5, size=(2, 2))
            assert lower <= shape(*points).length() <= upper


def test_verify_content_limits():
    def panel(x, y, token="line"):
        return json.dumps(
            {
                "panels": [
                    {"name": "a", "verts": [x], "edges": [["line"]]},
                    {"name": "b", "verts": [y], "edges": [[token]]},
                ]
            }
        )

    verify_content(panel(1, 2), panel(1, 3), {"b"})
    for alt in (panel(2, 2), panel(1, 2, "arc")):
        with pytest.raises(ValueError):
            verify_content(panel(1, 2), alt, {"b"})
