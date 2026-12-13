from index_panel_starts import add_graph, measure


def test_reorder_and_cycle():
    train = (
        {"a": 5, "b": 4, "c": 3},
        [(("a", 2), ("b", 0), 0), (("b", 1), ("c", 2), 1)],
    )
    target = (
        {"x": 3, "y": 4, "z": 6},
        [(("x", 1), ("y", 2), 0), (("y", 1), ("z", 0), 0)],
    )
    trees = {"native": {}, "reordered": {}}
    add_graph(*trees.values(), train)
    z = measure(target, trees)
    assert z["native"]["first"] == 0
    assert z["reordered"]["singles"] == 2
    assert z["reordered"]["attached"] == 1
    assert z["reordered"]["edges"] == 1
    assert not z["reordered"]["every_edge"]
    same = measure(train, trees)
    assert same["native"]["second"]
    assert same["reordered"]["every_edge"]


def test_terminal_is_required():
    trees = {"native": {}, "reordered": {}}
    target = ({"a": 3, "b": 4}, [(("a", 0), ("b", 1), 0)])
    train = ({**target[0], "c": 4}, target[1])
    add_graph(*trees.values(), train)
    z = measure(target, trees)
    assert z["native"]["first"]
    assert z["reordered"]["every"]
    assert not z["reordered"]["second"]
