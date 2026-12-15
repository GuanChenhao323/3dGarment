from select_by_draft import choose, depth


def test_order_is_invariant_but_flip_and_topology_matter():
    ref = ({"a": 3, "b": 4}, [(("a", 0), ("b", 1), 1)])
    g = ({"y": 4, "x": 3}, [(("y", 3), ("x", 2), 1)])
    assert depth(g, ref) == 6
    assert depth(g, None) == 0
    assert depth(g, (g[0], [(("y", 3), ("x", 2), 0)])) == 3
    assert depth(g, (g[0], [(("y", 3), ("y", 2), 1)])) == 1


def test_count_only_support_and_rejection():
    v = [[0, 0], [1, 1], [6, 0], [0, 6]]
    shift = [[0, 0], [2, 3], [1, 0], [2, 4]]
    assert choose(v, shift) == {
        "geometry": 2,
        "program": 3,
        "both": 0,
        "either": 2,
        "count": 1,
        "shift": 1,
    }
    v = [[2, 2], [6, 1], [5, 4], [4, 6]]
    assert choose(v, shift)["both"] == 2
    assert choose(v, shift)["program"] == 3
    assert choose(v, shift)["count"] == 0
