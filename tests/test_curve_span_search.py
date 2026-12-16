from itertools import permutations

import numpy as np
import pytest
from curve_span_search import (
    arc_length,
    best_pairs,
    layouts,
    parameter,
    restrict,
    separated,
    spans,
)

from sewable.core.geometry import Arc, CubicBezier, Line, QuadBezier


@pytest.mark.parametrize(
    "e",
    [
        Line([0, 0], [8, 0]),
        QuadBezier([0, 0], [2, 8], [8, 0]),
        CubicBezier([0, 0], [1, 15], [3, 2], [8, 0]),
        *[
            Arc([0, 0], [8, 0], 6, major, side)
            for major in (True, False)
            for side in ("left", "right")
        ],
    ],
)
def test_exact_restriction(e):
    for a, b in ((0, 0.2), (0.1, 0.9), (0.2, 1), (0.4, 0.6)):
        part = restrict(e, a, b)
        for t in np.linspace(0, 1, 31):
            np.testing.assert_allclose(
                part.point(t), e.point(a + t * (b - a)), atol=1e-8
            )
    t = parameter(e, 0.25)
    assert arc_length(e, t) == pytest.approx(0.25 * arc_length(e), abs=1e-8)


def test_same_parent_and_wrap():
    assert spans(2, [(1, 0.75), (1, 0.25)]) == [
        (0, 0, 1),
        (1, 0, 0.25),
        (1, 0.25, 0.75),
        (1, 0.75, 1),
    ]
    with pytest.raises(ValueError):
        spans(2, [(0, 0.25), (0, 0.25)])
    assert (0, 5) not in separated(6, 2)
    assert len(layouts(8)) == 8
    assert len(layouts(9)) == 36


def test_pair_cache_matches_exhaustive():
    table = np.random.default_rng(71).normal(size=(7, 6))
    score, idx = best_pairs(table)
    for a, b in permutations(range(7), 2):
        truth = max(
            table[a, i] + table[b, j]
            for i, j in permutations(range(6), 2)
            if abs(i - j) not in (1, 5)
        )
        i, j = idx[a, b]
        assert score[a, b] == truth == table[a, i] + table[b, j]
