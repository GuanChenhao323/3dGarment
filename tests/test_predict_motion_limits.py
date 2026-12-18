"""A control point can exhaust the budget before either endpoint."""

import numpy as np
from predict_motion_limits import Problem, correct, geometry, raw_limits

from sewable.core.geometry import Line, QuadBezier
from sewable.core.pattern import Panel, Pattern


def drawing(s):
    v = s * np.array([[0.0, 0.0], [100.0, 0.0], [100.0, 30.0], [0.0, 30.0]])
    ends = [(i, (i + 1) % 4) for i in range(4)]
    e = [Line(v[i], v[j]) for i, j in ends]
    e[0] = QuadBezier(v[0], s * np.array([50.0, -100.0]), v[1])
    return Pattern("x", {"a": Panel("a", v, ends, e)}, [])


def test_hull_exhaustion():
    p, q = drawing(1.0), drawing(1.2)
    model = Problem()
    shifts, dl = geometry(q, q, model)
    start = len(model.rows)
    raw_limits(p, q, model, shifts, dl)

    def valid(scale):
        t = np.zeros(len(model.cost))
        t[dl["a", 0]] = p.edge(("a", 0)).length() * scale
        t[shifts["a", 1][0]] = 100.0 * scale
        return all(
            lo - 1e-7 <= sum(t[k] * v for k, v in row) <= hi + 1e-7
            for row, lo, hi in zip(
                model.rows[start:], model.lows[start:], model.highs[start:], strict=True
            )
        )

    assert valid(0) and valid(-0.005)
    assert not valid(0.005)


def test_infeasible_retains_direct(monkeypatch):
    monkeypatch.setattr("predict_motion_limits.adjust", lambda *args: None)
    assert correct(None, None, [], {}, {}, "scaled") == {"status": "limit"}
