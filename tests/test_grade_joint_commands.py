import numpy as np
import pytest
from grade_joint_commands import TESTS, difference, interval, selected


def test_paired_interaction():
    r = {
        "typed_joint": {"full": 1},
        "typed_base": {"full": 0},
        "marginal_joint": {"full": 1},
        "marginal_base": {"full": 1, "mode_full": 0},
    }
    assert difference(r, TESTS["combined"], "full") == 1
    assert difference(r, TESTS["interaction_marginal"], "full") == 1
    r["marginal_base"]["full"] = 0
    assert difference(r, TESTS["interaction_marginal"], "full") == 0


def test_groups():
    z = np.array([[1.0, 0], [-1.0, 0], [1.0, 0], [-1.0, 0]])
    n, q = interval(z, [0, 0, 1, 1])
    assert n == 2 and not np.any(q)
    n, t = interval(z, range(4))
    assert n == 4 and t[0, 0] < 0 < t[1, 0]
    with pytest.raises(ValueError):
        interval(z, [1] * 4)


def test_ambiguous_groups():
    m = {
        "bank": [[], [], [], ["a", "b"]],
        "vocab": [[(), (1, 1)], [(), ((1, 2, 0), (2, 1, 1))]],
    }
    assert selected([1, 1], m) == (1, 2)
    assert selected([0, 0], m) == (0, 0)
    with pytest.raises(ValueError):
        selected([1, 2], m)
