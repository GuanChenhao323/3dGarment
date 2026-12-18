from itertools import product

import pytest
from port_exchanges import components, exchange, legal_actions, owners


def test_partition_exact_for_all_binary_swaps():
    a = {
        ("a",): (1, 0, 0),
        ("b",): (1, 0, 0),
        ("a", "b"): ((0, 0, 0),),
        ("d",): (1, 1, 0),
        ("d", "d"): ((0, 1, 0),),
    }
    b = {
        ("a",): (1, 0, 0, 0),
        ("c",): (1, 0, 0),
        ("a", "c"): ((0, 0, 0),),
        ("d",): (1, 1, 0),
        ("d", "d"): ((0, 1, 1),),
        ("e",): (0, 0, 0),
    }
    parts = components(a, b, owners(a), owners(b))
    assert sorted(map(len, parts)) == [1, 1, 1, 4]
    keys = [k for part in parts for k in part]
    for mask in product([0, 1], repeat=len(keys)):
        take = {k for k, z in zip(keys, mask, strict=True) if z}
        candidate = exchange(a, b, take)
        ok = all(not take.intersection(c) or take.issuperset(c) for c in parts)
        if ok:
            assert legal_actions(candidate)
            owners(candidate)
        else:
            with pytest.raises(ValueError):
                owners(candidate)


def test_global_limits_and_identity():
    a = {("a",): (1, 1, 0), ("a", "a"): ((0, 1, 1),)}
    assert not components(a, a, owners(a), owners(a))
    assert legal_actions(a)
    assert legal_actions(a | {("b",): (0,) * 318}) is None
    assert legal_actions({("b",): (0,) * 3}) is None
    assert (
        legal_actions(
            {
                ("a",): (1,) * 129,
                ("b",): (1,) * 129,
                ("a", "b"): tuple((j, j, 0) for j in range(129)),
            }
        )
        is None
    )
