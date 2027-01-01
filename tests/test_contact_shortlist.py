import numpy as np
import pytest

from experiments.structure.contact_shortlist import fill, lists, signature


def test_match_rotated_rings_reversed_operands_and_coincident_panels():
    a = {("a",): (1, 0, 1), ("b",): (1, 1), ("a", "b"): ((0, 1, 0),)}
    b = {("x",): (1, 1), ("y",): (1, 1, 0), ("x", "y"): ((0, 1, 2),)}
    expected = signature(a, ("a", "b"))
    assert expected == signature(b, ("x", "y"))
    b["x", "y"] = ((0, 1, 3),)
    assert expected != signature(b, ("x", "y"))
    h = {("z",): (1, 0, 1, 1), ("z", "z"): ((0, 2, 0),)}
    assert signature(h, ("z", "z")) == (True, ((0, (2, 0, 2, 1), (2, 1, 2, 0)),))


def test_tiers_and_equal_budget():
    rows = np.array([[i, 0] for i in range(32)])
    v = fill([(40, 0), (4, 0)], rows)
    assert v.shape == (32, 2) and v[:3, 0].tolist() == [40, 4, 0] and v[-1, 0] == 30
    with pytest.raises(ValueError):
        fill([(40, 0)], rows[:4])
    book = {
        ((1,), None): (np.array([0, 1]), {0: [(1.0,)], 1: [(2.0,)]}),
        ((1,), 4): (np.array([1]), {1: [(2.0,)]}),
    }
    x = lists(book, (1,), ("absent",), 4, np.eye(2), {})
    assert [r[:, 0].tolist() for r in x] == [
        [1.0, 2.0],
        [1.0, 2.0],
        [2.0, 1.0],
        [2.0, 1.0],
    ]
