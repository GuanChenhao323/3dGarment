from collections import Counter
from itertools import combinations
from random import Random

from audit_ordered_instructions import annotated
from panel_inventory import LEVELS, Library, inventories


def bags(neighbors, shift=0, owner="a", flip=0, side=0):
    x, y, z = neighbors
    d = (
        {owner: 5, x: 3, y: 3, z: 3},
        [((owner, (i + shift) % 5), (p, i), flip) for i, p in enumerate(neighbors)],
    )
    return inventories(annotated(d, ops=[("gather", side, 1.3), 0, 0]))


def test_erase_names_not_neighbor_coincidence():
    a = bags(("b", "b", "c"))
    b = bags(("x", "x", "y"), 3, "q")
    assert all(a[k] == b[k] for k in LEVELS)
    assert a["named_sewn_order"] != b["named_sewn_order"]
    assert a["exact_order"][0] != bags(("b", "z", "c"))["exact_order"][0]
    assert a["sewn_order"] != bags(("b", "b", "c"), flip=1)["sewn_order"]
    c = bags(("b", "b", "c"), side=1)
    assert a["sewn_order"] == c["sewn_order"]
    assert a["sewn_donor"] != c["sewn_donor"]


def test_loops_and_empty_panels():
    def special(i):
        data = ({"a": 5, "b": 3}, [(("a", 0), ("a", i), 1)])
        return inventories(annotated(data, ops=[0]))

    assert special(1)["sewn_order"] == special(3)["sewn_order"]
    assert special(1)["exact_order"] != special(3)["exact_order"]
    assert len(special(1)["sewn_order"]) == 2


def test_compare_two_sources_to_exhaustive():
    rng = Random(1212)
    for _ in range(90):
        items = [
            [rng.randrange(5) for _ in range(rng.randrange(1, 6))] for _ in range(7)
        ]
        index = Library(items)
        t = Counter(rng.randrange(6) for _ in range(rng.randrange(1, 9)))
        v = index.cover(t)
        assert v["two"] == any(t <= a + b for a, b in combinations(index.bags, 2))
        assert v["one"] == any(t <= a for a in index.bags)
        assert v["identical"] == (t in index.bags)
    z = Library([[1], [2]]).cover(Counter([1, 1, 2]))
    assert z["complete"] and not z["two"]
