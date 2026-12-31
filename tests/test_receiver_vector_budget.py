import math

import numpy as np

from experiments.structure import receiver_vector_budget as p


def test_whole_vector_uses_receiving_edge():
    c = (1, 5, 0)
    targets = np.log([[1.05, 1.5, 1.0]] * 3)
    choices = np.log([[1.06, 1.51, 1.0], [1.05, 1.5, 1.0]])
    lengths = np.asarray(
        [[300.0, 300.0, 0.0], [400.0, 300.0, 0.0], [300.0, 500.0, 0.0]]
    )
    assert p.covered(c, choices, targets, lengths).tolist() == [
        [True, False, False],
        [True, True, True],
    ]


def test_residual_coverage_and_ties():
    # Prefer the largest number of new hits, then the more distant remaining point.
    pts = np.asarray([[0.0], [-1.0], [1.0], [2.0]])
    hits = np.array([[1, 0, 0, 0], [0, 1, 1, 0], [1, 0, 1, 1], [0, 0, 0, 1]], bool)
    assert p.choose(pts, hits, 3) == [0, 1, 3]


def test_tie_break_and_real_vector_constraint():
    pairs = [
        ((math.log(1.12 + i * 0.01), math.log(1.9 - i * 0.01)), (500.0, 450.0))
        for i in range(21)
    ]
    center = pairs[10][0]
    for _, entry, stats, limited in p.menus((5, 6), center, pairs):
        assert limited and entry["vectors"][0] == list(center)
        assert stats[0] == 15 and stats[1] == 21
        assert all(tuple(x) in {v for v, _ in pairs} for x in entry["vectors"])
