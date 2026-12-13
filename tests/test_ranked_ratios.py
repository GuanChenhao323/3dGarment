from itertools import product

import numpy as np
from ranked_ratios import GRID, combine, feasible, groups, ranked, windows


def test_shared_windows_require_complete_links():
    w = np.array([[1, 0.8, 0.3], [0.8, 1, 0.7], [0.3, 0.7, 1]])
    feasible_masks = np.ones((3, len(GRID)), bool)
    assert groups(w, feasible_masks) == [(0, 1), (2,)]
    feasible_masks[0, 1:] = False
    feasible_masks[1, 0] = False
    assert groups(w, feasible_masks) == [(0,), (1, 2)]
    assert not feasible((100, 100), (250, 260)).any()


def test_disjoint_mass_and_rank():
    mask = np.ones_like(GRID, bool)
    pdf = np.zeros_like(GRID)
    pdf[[0, 1, 120]] = [0.27, 0.25, 0.48]
    result = windows(pdf, 500, mask)
    assert result == [(0, 0.52), (120, 0.48)]
    assert windows(pdf, 1, mask) == [(120, 1.0)]
    q = ranked(
        [(0, 1)], np.stack([pdf, pdf]), [500, 500], np.stack([mask, mask]), [1, 0]
    )
    assert q == [(1, 0), (0, 0), (120, 120)]


def test_top_products():
    groups_ = [[(0, 0.72), (1, 0.28)], [(0, 0.63), (1, 0.37)], [(0, 0.86), (1, 0.14)]]
    expected = sorted(
        ((-np.log([x[1] for x in a])).sum(), tuple(x[0] for x in a))
        for a in product(*groups_)
    )
    assert [v for _, v in combine(groups_)] == [v for _, v in expected[:5]]
