from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")
from choose_cut_panels import certified, forced

from sewable.core.geometry import Arc, CubicBezier, Line


def test_matches_exhaustive_switch_sets():
    rng = np.random.default_rng(123)
    range(5)
    for _ in range(150):
        tables = [
            (int(rng.integers(5)), int(rng.integers(5)), rng.choice([2.0, 3.0, 3.1], 4))
            for _ in range(14)
        ]
        got = forced({0}, {4}, tables)
        valid = []
        for n in range(4):
            for ids in combinations([1, 2, 3], n):
                s = {0, *ids}
                if all(
                    v[0] > 3 or v[2 * (a in s) + (b in s)] <= 3 for a, b, v in tables
                ):
                    valid.append(s)
        assert (got is None) == (not valid)
        if valid:
            assert got == set.intersection(*valid)


def test_bound_checks_controls_and_unsupported_arcs():
    def panel(e):
        return SimpleNamespace(endpoints=[(0, 1)], edges=[e])

    a = panel(Line([0, 0], [20, 0]))
    assert certified(a, panel(Line([5, 5], [20, 0])))
    assert not certified(a, panel(Line([6, 5], [20, 0])))
    b = panel(CubicBezier([0, 0], [3, 0], [14, 0], [20, 0]))
    assert not certified(b, panel(CubicBezier([0, 0], [3, 11], [14, 0], [20, 0])))
    c = panel(Arc([0, 0], [20, 0], 20))
    assert not certified(c, c)
