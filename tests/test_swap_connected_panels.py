import pytest
from score_anonymous_beam import shape
from stitch_topology import contour_key
from swap_connected_panels import (
    decode,
    library,
    partitions,
    serialize,
    split,
    substitute,
)


def test_composition_not_consecutive():
    sizes = [4, 4, 5, 6]
    edges = [((2, 0), (0, 3), 1), ((1, 2), (3, 1), 1), ((2, 1), (1, 3), 0)]
    t = serialize(sizes, edges)
    a, b = decode(t)
    assert serialize(a, b) == t
    assert {0, 2} in list(partitions(a, b))
    assert len(library(t)) >= 1
    x = split(a, b, {0, 2})
    y = split([5, 5, 6, 3], edges, {0, 2})
    n, w = substitute(x, y)
    assert n == (5, 4, 6, 6)
    assert contour_key(dict(enumerate(n)), edges) == contour_key(
        *shape(serialize(n, w))
    )
    assert substitute(x, x) is None


def test_replace_count_and_flip():
    x = split([4, 4], [((1, 0), (0, 3), 1)], {1})
    y = split([3, 4, 5], [((2, 0), (1, 0), 1), ((1, 2), (0, 2), 1)], {1, 2})
    n, pairs = substitute(x, y)
    assert n == (4, 4, 5)
    assert ((1, 2), (0, 3), 1) in pairs
    z = split([4, 4], [((1, 0), (0, 3), 0)], {1})
    with pytest.raises(ValueError):
        substitute(x, z)
