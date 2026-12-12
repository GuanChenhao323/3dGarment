import numpy as np
import pytest
from anonymous_pattern import CLOSE, END, FREE, OPEN
from seam_fragments import Index, encode, join, split


def test_join_ports():
    a = encode([3, 5], [(0, 4, 0), (2, 6, 1)])
    b = encode([4, 3], [(1, 6, 1), (2, 4, 0)])
    c = a[:1] + b[1:]
    assert join(c) == ([3, 3], ((0, 5, 0), (2, 3, 1)))
    assert encode(*join(c)) == c
    with pytest.raises(ValueError):
        join(a[:1] + encode([4, 3], [(2, 5, 0)])[1:])


def test_open_flip_and_reversal():
    s = split([OPEN + 3, FREE, CLOSE, END])
    assert join(s) == ([3], ((0, 2, 1),))
    assert encode([3], [(2, 0, 1)]) == s
    with pytest.raises(ValueError):
        encode([3], [(0, 1, 1), (2, 1, 0)])


def test_support():
    a = encode([3, 5], [(0, 4, 0), (2, 6, 1)])
    b = encode([4, 3], [(1, 6, 1), (2, 4, 0)])
    c = a[:1] + b[1:]
    for mode in ("ports", "actions", "lengths"):
        idx = Index([a, b, c], mode)
        assert idx.support(c, np.array([2, 1, 3])) == {
            "whole": 3,
            "splice": 2,
            "atoms": 1 if mode == "lengths" else 2,
        }
        assert idx.support(c, np.array([2, 3, 1])) == {
            "whole": 1,
            "splice": 1,
            "atoms": 1,
        }
