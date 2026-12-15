import math

import pytest
from anonymous_pattern import plan
from boundary_bundles import compile_actions
from read_bundle_roles import emit, flip, named_keys


def test_ordered_roles():
    for side in (0, 1):
        for role in range(5):
            assert flip(flip(role, side), side) == role
        assert emit((0, 0.0), side) == 0
        for donor in (0, 1):
            assert emit((donor + 1, math.log1p(0.05)), side) == [
                "ease",
                donor ^ side,
                pytest.approx(0.05),
            ]
            assert emit((donor + 3, math.log(1.47)), side) == [
                "gather",
                donor ^ side,
                pytest.approx(1.47),
            ]


def test_bundle_uses_all_peers():
    masks = {("a",): (1, 1, 0), ("z",): (1, 1, 1, 1)}
    links = {("a", "z"): ((0, 1, 2), (1, 0, 1)), ("z", "z"): ((2, 3, 0),)}
    _, pairs, _ = plan(compile_actions(masks | links))
    keys = named_keys(masks, links, pairs)
    assert [(a, b, i, j) for a, b, _, i, j in keys] == [
        ("a", "z", 1, 0),
        ("a", "z", 0, 1),
        ("z", "z", 2, 3),
    ]
    pairs[0][-1] ^= 1
    with pytest.raises(ValueError):
        named_keys(masks, links, pairs)
