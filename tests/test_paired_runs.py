from paired_runs import descriptors, mixing, reduce_runs


def graph(a, b, f, n=5):
    return {"p": n, "q": n}, [
        (("p", i), ("q", j), f) for i, j in zip(a, b, strict=True)
    ]


def test_split_across_zero():
    split = graph([4, 0], [2, 1], 1)
    ref = graph([0], [3], 1, 4)
    reduced, groups = reduce_runs(split)
    assert len(groups) == 1 and len(groups[0]) == 2
    assert descriptors(split)["paired"] == descriptors(ref)["exact"]
    assert descriptors(split)["exact"] != descriptors(ref)["exact"]
    assert descriptors(reduced)["paired"] == descriptors(split)["paired"]
    assert len(reduce_runs(graph([4, 0], [2, 3], 1))[1]) == 2
    assert len(reduce_runs(graph([4, 0], [2, 3], 0))[1]) == 1
    assert len(reduce_runs(graph([4, 0], [2, 4], 0))[1]) == 2


def test_self_and_cycles():
    s = {"p": 5}, [(("p", 0), ("p", 4), 1), (("p", 1), ("p", 3), 1)]
    assert len(reduce_runs(s)[1]) == 2
    full = graph([0, 1, 2], [2, 1, 0], 1, 3)
    assert reduce_runs(full)[0][0] == {"p": 1, "q": 1}
    assert descriptors(full)["joint"] == descriptors(graph([0], [0], 1, 1))["exact"]


def test_mixed_rules():
    a, b = reduce_runs(graph([1, 2], [3, 4], 0))[1][0]
    z = mixing([[a, b]], {a: ("gather", 0, 1.2), b: ("gather", 1, 1.2)})
    assert z == {"blocks": 1, "inside": 2, "mixed_type": 0, "mixed_rule": 1}
    assert (
        mixing([[a, b]], {a: ("gather", 0, 1.2), b: ("seam_equal",)})["mixed_type"] == 1
    )
