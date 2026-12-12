import itertools

import numpy as np
import pytest
from match_witness import blocks, minimum, regularize, total


def test_one_independent_choice_per_component():
    # Repeated components may be permuted and each may be reversed independently.
    left = ({i: 3 for i in range(4)}, [((0, 1), (1, 1), 0), ((2, 0), (3, 2), 0)])
    right = ({i: 3 for i in range(4)}, [((0, 2), (2, 2), 0), ((1, 1), (3, 0), 0)])
    parts = blocks(left, right)
    for k in range(12):
        c = np.random.default_rng(k).random((4, 4))
        v, match = minimum(parts, range(4), range(4), c)
        truth = min(
            sum(c[i, j] for i, j in enumerate(p))
            for p in itertools.permutations(range(4))
            if set(p[:2]) in ({0, 2}, {1, 3})
        )
        assert v == pytest.approx(truth)
        assert v == pytest.approx(total(c, match))
    right[1][1] = ((1, 1), (3, 0), 1)
    with pytest.raises(ValueError):
        blocks(left, right)


def test_no_reversal_of_panel():
    a = ({"x": 7}, [(("x", 0), ("x", 1), 1), (("x", 2), ("x", 4), 0)])
    b = ({"y": 7}, [(("y", 6), ("y", 5), 1), (("y", 4), ("y", 2), 0)])
    with pytest.raises(ValueError):
        blocks(a, b)


def test_bounded_placement():
    d = np.diag([150.0, 150.0])
    c = np.array([[0, 0.43], [0.45, 0.0]])
    base, alt = regularize(c, d)
    assert base == ((0, 0), (1, 1)) and alt == ((0, 1), (1, 0))
    assert regularize(5 * c, d) == (base, base)
    for k in range(20):
        rng = np.random.default_rng(k)
        c, d = rng.random((2, 5, 8)) * 4
        a, b = regularize(c, d)
        assert total(c, b) <= total(c, a) + 2.00000001 and total(d, b) <= total(d, a)


def test_archived_row_has_metadata():
    pytest.importorskip("torch")
    from audit_match_witness import FIELDS, validate

    row = {
        "rank": 1,
        "unseen": 1,
        "base": dict.fromkeys(FIELDS, 0),
        "placement": dict.fromkeys(FIELDS, 0),
        "evidence": {},
    }
    validate(row, None, "parallel")
    row["placement"]["exact"] = 1
    with pytest.raises(ValueError):
        validate(row, None, "parallel")
