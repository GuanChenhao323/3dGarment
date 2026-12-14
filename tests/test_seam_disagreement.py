import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import linprog

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from seam_disagreement import compatible, mismatch

A, B = ("a", 0), ("b", 0)
E = ["seam_equal", A, B]


def test_disjoint_and_touching():
    op = ["gather", A, B, 2]
    assert not compatible((80, 120), (40, 120), [E, op])
    assert compatible((12, 30), (0, 90), [E, op], 3)
    assert not compatible((12.001, 30), (0, 90), [E, op], 3)
    assert compatible((90, 90), (100, 100), [["ease", B, A, 0.2]])
    assert not compatible((90, 90), (100, 100), [["ease", A, B, 0.2]])
    with pytest.raises(ValueError):
        compatible((1, 2), (1, 2), [E, ["seam_equal", B, ("x", 0)]])


def test_attribution():
    a = ["gather", A, B, 1.5]
    assert mismatch(a, ["gather", B, A, 1.6]) == "direction"
    assert mismatch(a, ["gather", A, B, 1.6]) == "amount"
    assert mismatch(E, a) == "type"
    assert mismatch(E, ["seam_equal", B, A]) == "same"


def test_elimination_against_independent_lp():
    rng = np.random.default_rng(447)
    for _ in range(180):
        ops = []
        coeff = []
        for _j in range(2):
            kind = rng.choice(["seam_equal", "ease", "gather"])
            ratio = rng.uniform(1, 2)
            order = 1 if rng.integers(2) else -1
            ops.append([kind, *(A, B)[::order], ratio - 1 if kind == "ease" else ratio])
            a = 1 if kind == "seam_equal" else 1 / ratio
            b = 1 / ratio if kind == "gather" else 1
            coeff.extend([[a, -1][::order], [-b, 1][::order]])
        bounds = np.sort(rng.uniform(1, 200, (2, 2)), axis=1)
        ans = linprog([0.0, 0.0], coeff, [3.0] * 4, bounds=bounds)
        assert ans.status in (0, 2)
        assert compatible(*bounds, ops, tol=3) == ans.success
