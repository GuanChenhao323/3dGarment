from audit_query_subdivision import PanelGraphs, coalesce, compare


def test_join_reversed_with_wrap():
    s = {"a": 4, "b": 4}
    z = [(("a", 3), ("b", 1), 1), (("a", 0), ("b", 0), 1)]
    u = {"a": 3, "b": 3}
    v = [(("a", 0), ("b", 2), 1)]
    r = compare((s, z), (u, v), PanelGraphs())
    assert r["coarse"] == 1 and not r["free"] and not r["exact"]
    assert r["longer"] == 1 and r["shifted"] == 2
    swapped = [(("a", 3), ("b", 0), 1), (("a", 0), ("b", 1), 1)]
    assert not compare((s, swapped), (u, v), PanelGraphs())["coarse"]


def test_self_and_fully_paired():
    s = {"a": 3, "b": 3}
    for f in (0, 1):
        z = [(("a", i), ("b", (-i if f else i) % 3), f) for i in range(3)]
        assert coalesce(s, z) == ({"a": 1, "b": 1}, [(("a", 0), ("b", 0), f)])
    assert coalesce({"a": 4}, [(("a", 0), ("a", 1), 1)])[0] == {"a": 3}


def test_free_split():
    t = {"a": 3, "b": 3}
    z = [(("a", 1), ("b", 1), 0)]
    a = compare((dict(t, b=4), z), (t, z), PanelGraphs())
    assert a["free"] == a["one_edge"] == a["shifted_one"] == 1 and not a["exact"]
