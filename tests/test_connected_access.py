from audit_connected_access import masks, search, swaps
from swap_connected_panels import library, serialize, split


def test_masks_invariant_to_origin_and_names():
    assert (
        masks(({0: 4}, [((0, 0), (0, 1), 1)]))[0]
        == masks(({"a": 4}, [(("a", 3), ("a", 0), 1)]))["a"]
    )


def test_order_and_permutation():
    e = [((0, 0), (1, 0), 0), ((0, 1), (1, 2), 0)]
    sizes = [5, 6]
    other = [4, 7]
    db = {
        i: (masks((dict(enumerate(s)), e)), library(serialize(s, e)))
        for i, s in enumerate([sizes, other])
    }
    graph = {0: 5, 1: 7}
    assert search(db, (graph, e), set())["ordered"] == 1
    flipped = [((0, 0), (1, 2), 0), ((0, 1), (1, 0), 0)]
    v = search(db, (graph, flipped), set())
    assert v["relaxed"] == 1 and v["ordered"] == 0
    assert not search({0: db[0]}, (graph, e), set())["relaxed"]


def test_flip_compatibility():
    e = [((0, 0), (1, 0), 0), ((0, 1), (1, 2), 1)]
    part = split([4, 4], e, {0})
    assert [p for _, p in swaps(part, part, True)] == [(0, 1)]
