from read_seam_neighborhoods import (
    canonical,
    change,
    collective,
    descriptors,
    graph_id,
    infer,
)


def test_graph_exclusion_handles_subdivision_rotation_order():
    a = {"a": 4, "b": 4}
    e = [(("a", 1), ("b", 0), 1), (("a", 2), ("b", 3), 1)]
    b = {"x": 5, "y": 4}
    f = [(("y", 2), ("x", 3), 1), (("y", 3), ("x", 2), 1)]
    assert graph_id(a, e) == graph_id(b, f)
    assert graph_id(a, e) != graph_id(b, [(*f[0][:2], 0), f[1]])
    items = [("seen", (1, 0.02), (0, 0))] * 6 + [("outside", (4, 0.4), (2, 0.02))]
    n, (p, g, h) = collective(items, "seen")
    assert (n, p, g, h) == (1, (4, 0.4), (2, 0.02), (0, 0))


def test_swap_both_sides():
    sizes = {"x": 4, "y": 5, "z": 4}
    edges = [(("x", 0), ("y", 0), 1), (("x", 1), ("z", 2), 0)]
    a, b = next(descriptors(sizes, edges))
    rev = [(q, p, f) for p, q, f in edges]
    assert next(descriptors(sizes, rev)) == (b, a)
    assert canonical(a, b)[0] == canonical(b, a)[0]
    for k in range(5):
        assert change(change(k, 1), 1) == k
    assert change(1, 1) == 2 and change(3, 1) == 4


def test_hierarchy_and_symmetry():
    item = ("match", (1, 0.02), (2, 0.02))
    other = ("else", (4, 0.4), (3, 0.4))
    tables = [{"k": [other]}, {"s": [other]}, {"f": [item] * 5}]
    keys = [
        (0, [("k", 0, False), ("s", 1, False), ("f", 0, False)]),
        (1, [("k", 0, False), ("z", 0, True), ("t", 0, True)]),
    ]
    r = infer(tables, "match", keys, {})
    old = r["full"]["neighbor"]["rules"]["program"]
    new = r["excluded"]["neighbor"]["rules"]["program"]
    assert old[0][:2] == ["ease", 0] and new[0][:2] == ["gather", 0]
    assert old[1] == new[1] == 0
