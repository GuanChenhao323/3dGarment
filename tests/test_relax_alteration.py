import math

import numpy as np
import pytest
from relax_alteration import policies, relax, votes

from sewable.core.geometry import QuadBezier
from tests.test_alterations import square


@pytest.mark.parametrize("curve", [None, QuadBezier([0, 0], [150, -25], [300, 0])])
def test_two_endpoints(curve):
    p = square(300, top=curve)
    q, s = relax(p, ("a", 0), 10.0)
    assert s["motion"] <= 10.00001
    assert len(s["vertices"]) == 2
    assert q.panels["b"] is p.panels["b"]
    for k, e in enumerate(p.panels["a"].edges):
        r = q.edge(("a", k))
        assert r.length() == pytest.approx(e.length() - (10 if k == 0 else 0))
        for t in np.linspace(0, 1, 51):
            assert np.linalg.norm(r.point(t) - e.point(t)) <= s["motion"] + 1e-7


def test_role_votes():
    x = [[(1, math.log(1.05)), (2, math.log(1.05))]] * 9 + [
        [(3, math.log(1.2)), (0, 0)]
    ]
    assert votes(x, 105, 100) == {"n": 10, "program": 9, "geometry": 0}
    assert votes(x, 100, 105) == {"n": 10, "program": 0, "geometry": 9}
    assert votes(x, 120, 100) == {"n": 10, "program": 1, "geometry": 0}
    assert votes([], 120, 100) == {"n": 0, "program": 0, "geometry": 0}
    o = {"original": 0, "program": 1, "measured4": 0}
    assert policies(o, votes(x, 105, 100)) == {
        "agreement": 0,
        "support_program": 1,
        "support_geometry": 0,
    }
    assert policies(o, votes(x[:4], 105, 100))["support_program"] == 0
    assert all(policies(dict(o, original=1), votes([], 105, 100)).values())
