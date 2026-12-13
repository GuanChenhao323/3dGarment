import numpy as np
from predict_gather_risk import GRID, masks, risks
from scipy.optimize import linprog


def test_box_matches_lp():
    rng = np.random.default_rng(11)
    for _ in range(60):
        box = [sorted(rng.uniform(5, 200, size=2)) for _ in range(2)]
        u, v = rng.uniform(0.34, 0.9, size=2)
        single, joint = masks(*box, v, np.array([u]))
        for vals, ok in (([u], single), ([u, v], joint)):
            rows = [[x * k, -k] for x in vals for k in (-1, 1)]
            lp = linprog([0, 0], A_ub=rows, b_ub=[3] * len(rows), bounds=box)
            assert lp.success == bool(ok[0])


def test_boundary_closed():
    a, b = masks((120, 120), (55, 65), 0.5, np.array([0.45, 0.55, 0.56]))
    assert a.all() and b.tolist() == [True, True, False]


def test_empty_and_nonempty_mass():
    z = np.zeros(len(GRID))
    z[0] = 1
    d = risks((100, 100), (80, 80), 100, 0.8, z)
    assert d["fallback"] == 1 and d["conditional"] == d["uniform"]
    d = risks((100, 100), (10, 15), 100, 0.8, z)
    assert d["conditional"] == 1
    d = risks((100, 100), (25, 75), 100, 0.8, z)
    assert d["fallback"] == 0 and d["conditional"] == 1
