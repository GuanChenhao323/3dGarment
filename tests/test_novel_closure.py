import pytest

from experiments.structure.novel_closure import contrast


def test_shared_not_independent_minima():
    # The favorable matches for the two methods are mutually exclusive.
    blocks = [[[[{0: 0, 1: 1}, {0: 1, 1: 0}]]]]

    def local(m):
        a = m[0]
        return [(a, a), (1 - a, 1 - a), (a, a), (1, 1)]

    best, pairs = contrast(blocks, 1, local)
    assert best["free"]["excluded"] == best["predicted"]["excluded"] == 0
    assert pairs["free"]["excluded"] == {"low": -1, "high": 1}
    assert pairs["equal"]["over"] == {"low": 0, "high": 0}
    assert pairs["shift"]["over"] == {"low": 0, "high": 1}


def test_component_assignment():
    block = [
        [[{2 * i: 2 * j, 2 * i + 1: 2 * j + 1}] for j in range(2)] for i in range(2)
    ]

    def local(m):
        return [(0, 0), (1, 1), (0, 1), (0, 0)]

    _, p = contrast([block], 2, local)
    assert p["free"]["excluded"] == {"low": 2, "high": 2}
    with pytest.raises(ValueError, match="Wrong total"):
        contrast([block], 3, local)
