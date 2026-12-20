import pytest
from check_panel_port_limit import failure, singletons
from fragment_cover import Layout, graph, verify


def test_one_sided_annotations_and_flip():
    d = ({"a": 3, "b": 4}, [(("a", 1), ("b", 2), 1)])
    a, b, c = [
        singletons(graph(d, ops=[op]))
        for op in (["ease", 0, 0.1], ["ease", 1, 0.2], ["gather", 0, 1.1])
    ]
    assert a[0] == b[0] == c[0]
    assert a[1] == b[1] != c[1]
    assert a[2] != b[2]
    other = singletons(graph((d[0], [(("a", 1), ("b", 2), 0)]), ops=[0]))
    assert other[0] != a[0]


def test_five_port_obstruction():
    d = ({0: 5, 1: 5}, [((0, i), (1, i), 1) for i in range(5)])
    t = Layout(graph(d, ops=[0] * 5))
    assert list(t.fragments(4)) == [3]
    groups = singletons(t.table)[2]
    plan = [(0, order, order) for _, order in groups]
    verify(t, [t.table], plan, True, 5)
    with pytest.raises(ValueError):
        verify(t, [t.table], plan, True, 4)
    assert failure({3: ("a", ())}, 1, {"a": 2}, False, 3) == "width"
    assert (
        failure({3: ("a", ()), 6: ("b", ())}, 1, {"a": 1, "b": 1}, False, 7)
        == "conflict"
    )
