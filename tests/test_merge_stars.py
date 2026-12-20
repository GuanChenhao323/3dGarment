from itertools import product

import pytest

from experiments.structure.merge_stars import (
    ABSENT,
    assemble,
    coverage,
    enumerate_choices,
    extract,
    measure,
    restore,
)


def triple(a, b, r=False, f=1):
    return {"x": a, "y": b, "z": 3}, [
        (("x", 0), ("y", int(r)), 0),
        (("x", 1), ("y", int(not r)), f),
        (("x", 2), ("x", 3), 0),
    ]


def test_compatible_new_contour():
    pool = {"j": extract(triple(5, 2)), "p": extract(triple(4, 3))}
    picks, stop = enumerate_choices(pool)
    assert len(picks) == 4 and not stop
    target = triple(5, 3)
    m = measure(pool, picks, target)
    assert not m["intact"]["exact"] and m["union"]["exact"]
    assert assemble(extract(target)) == target
    assert enumerate_choices(pool, 2) == (picks[:2], 1)


@pytest.mark.parametrize("graph", [triple(4, 3, True), triple(4, 3, f=0)])
def test_order_and_direction(graph):
    pool = {"j": extract(triple(5, 2)), "p": extract(graph)}
    assert len(enumerate_choices(pool)[0]) == 2
    with pytest.raises(ValueError):
        restore(pool, {"x": "j", "y": "p", "z": "p"})


def test_presence_dart_and_direct_enumeration():
    pool = {
        "j": extract(triple(5, 2)),
        "p": extract(({"y": 3, "v": 2}, [(("y", 1), ("v", 0), 0)])),
    }
    assert pool["j"]["x"].degree() == 4
    feasible = set()
    for keys in product(pool, repeat=4):
        pick = dict(zip("xyzv", keys, strict=True))
        try:
            g = restore(pool, pick)
        except ValueError:
            continue
        if g[0]:
            feasible.add(str(assemble(extract(g))))
    proposals, stop = enumerate_choices(pool)
    assert not stop
    assert {str(assemble(extract(restore(pool, p)))) for p in proposals} == feasible
    assert coverage(pool, pool["p"])["neighbors"]
    assert not coverage(pool, {"new": pool["p"]["v"]})["inventory"]
    assert ABSENT.degree() == 0
