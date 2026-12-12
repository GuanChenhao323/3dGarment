from audit_free_runs import audit


def test_cyclic_wrap_and_head_limit():
    g = ({"x": 4}, [(("x", 1), ("x", 2), 1)])
    a = ({"y": 3}, [(("y", 0), ("y", 1), 1)])
    assert audit(g, a, 5) is None
    assert audit(a, g, 5) == {("y", 2): 2}
    h = ({"x": 9}, g[1])
    assert audit(g, h, 5) == {("x", 3): 7}
    assert audit(a, h, 5) is None


def test_match_components():
    a = ({"x": 3, "y": 4}, [])
    b = ({"a": 4, "b": 3}, [])
    assert audit(a, b, 5) == {}
    assert audit(a, ({"a": 4, "b": 5}, []), 5) == {("x", 0): 5}
    assert audit(a, ({"a": 3}, []), 5) is None
