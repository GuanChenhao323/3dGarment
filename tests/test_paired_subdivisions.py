from paired_subdivisions import inventory, keys


def test_reversed_wrap():
    data = ({"a": 5, "b": 5}, [(("a", 4), ("b", 2), 1), (("b", 1), ("a", 0), 1)])
    k, s, b = keys(data)
    assert b["a"][-1] == [4, 0] and b["b"][1] == [1, 2]
    assert len(s[1]) == 1
    assert k["paired"] == keys(s)[0]["exact"]
    counts, labels = inventory(data, [["gather", 0, 1.2], ["gather", 1, 1.2]], s, b)
    assert counts["mixed"] == 0 and labels == [("gather", 0, 1.2)] * 2
    assert inventory(data, [0, ["gather", 1, 1.2]], s, b)[0]["mixed"] == 1


def test_nonconsecutive_flip_and_dart():
    for p in ([[0, 0, 0], [1, 1, 0]], [[0, 0, 0], [1, 1, 1]], [[0, 0, 0], [1, 2, 0]]):
        d = ({"a": 4, "b": 4}, [(("a", i), ("b", j), f) for i, j, f in p])
        assert len(keys(d)[1][1]) == (1 if p[1] == [1, 1, 0] else 2)
    dart = ({"a": 5}, [(("a", 0), ("a", 4), 1), (("a", 1), ("a", 3), 1)])
    assert len(keys(dart)[1][1]) == 2


def test_cycle_no_origin():
    d = ({"a": 3, "b": 3}, [(("a", i), ("b", i), 0) for i in range(3)])
    assert len(keys(d)[1][1]) == 3
