"""Test secondary grade accounting and the scoped matching intervention."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from experiments.structure import sewn_verification as s


def test_restrict_does_not_see_partner():
    def p(k, used):
        return SimpleNamespace(
            panels={k: None},
            stitches=[SimpleNamespace(a=(k, i), b=(k, j)) for i, j in used],
        )

    left = p("x", [(1, 3), (0, 4)])
    other = p("x", [(1, 4), (0, 3)])
    right = p("y", [(4, 2), (1, 0)])
    expected = {0: 0, 1: 1, 3: 2, 4: 4}

    def samples(panel, c):
        return [np.array([[i, 0], [i, 1]], float) for i in range(5)]

    with (
        patch.object(s.metrics, "_edge_samples", samples),
        patch.object(s.metrics, "polygon_centroid", return_value=0),
        patch.object(s.metrics, "panel_outline", return_value=None),
    ):
        for data in (left, other):
            f = s.restrict(data, right)
            assert f(SimpleNamespace(name="x"), SimpleNamespace(name="y")) == expected
            with pytest.raises(ValueError):
                f(None, None, max_cost_mm=3)


def test_first_failure():
    v = dict.fromkeys(
        (*s.FIELDS, "t1_fail", "over", "solver_failed", "relation_rejected"), 0
    )
    assert s.project(v)["reason"] == "incomplete"
    v["complete"] = 1
    assert s.project(v)["reason"] == "t2"
    v.update(strict=1, t1_fail=1, over=2)
    assert s.project(v)["reason"] == "cut"
    v.update(t1_fail=0)
    assert s.project(v)["reason"] == "length"
    v.update(over=0)
    assert s.project(v)["reason"] == "rematch"
    v.update(verified=1)
    assert s.project(v)["reason"] == "verified"
    with pytest.raises(ValueError):
        s.project({**v, "strict": 0})
