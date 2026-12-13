from itertools import permutations, product

import pytest

from scripts.audit_edge_capacity import endpoints, reason, shortage, stage


def test_split_relaxation():
    for degrees in product(range(1, 6), repeat=3):
        caps = [3, 5, 4, 3]
        brute = min(
            sum(max(0, d - c) for d, c in zip(degrees, seq, strict=True))
            for seq in permutations(caps, len(degrees))
        )
        assert shortage(caps, degrees) == (0, brute)
    assert shortage([4], [2, 2]) == (1, 0)


def test_stages():
    a, b, c, d = [("p", j) for j in range(4)]
    old = {(a, b), (c, d)}

    def compare(new):
        return stage(0, 0, True, 0, True, old, new)

    assert compare(old) == "complete"
    assert compare({(a, c), (b, d)}) == "change_partner"
    assert compare({(a, b), (c, ("p", 4))}) == "change_occupancy"
    assert compare({(a, b)}) == "change_count"
    with pytest.raises(ValueError):
        endpoints({(a, b), (a, c)})
    inv = {k: k for k in (a, b, c, d)}
    assert reason((a, b), {"p"}, inv, {a, b, c, d}, old) == "matched"
    assert reason((a, d), {"p"}, inv, {a, b, c, d}, old) == "partner"
    assert reason((a, d), {"p"}, inv, {a, b}, old) == "inactive"
    assert reason((a, d), {"p"}, {a: a}, {a, b}, old) == "edge"
    assert reason((a, d), set(), inv, {a, b}, old) == "panel"
